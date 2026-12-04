"""Real HTTP/WS transport with synthetic cameras and a recording motion backend.

Provider decisions are scripted; cuRobo compilation is substituted in the pour
test. Measurement, dispatch, plan caching, execution and receipts run normally.
"""
import asyncio
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from roboicl.config import load_task, render_official_task_prompt
from roboicl.paths import configure_imports
from roboicl.icl_pour_tools import ICL_POUR_NUMERICS_ROOT
from roboicl.icl_pour_native_bridge import ICLPourNativeMessageBridge
from roboicl.pour_route import search
from test_task_tool_integration import model_factory
from test_visual_feedback import observation, actions, call, response


@contextmanager
def provider(respond):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(payload)
            body = json.dumps(response([respond(payload, len(requests))])).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}/v1/responses', requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def roundtrip(model, exercise):
    configure_imports()
    from client_server.ws.model_client import WsModelClient
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    async def run():
        server = PolicyServer(model, PolicyServerConfig(host='127.0.0.1', port=0))
        await server.start()
        port = server._server.sockets[0].getsockname()[1]

        def client_calls():
            client = WsModelClient(url=f'ws://127.0.0.1:{port}',
                                   evaluation_id='offline', trial_id='wire',
                                   request_timeout_s=30)
            try:
                client.call('reset')
                exercise(client)
            finally:
                client.close()
        try:
            await asyncio.to_thread(client_calls)
        finally:
            await server.stop()
    asyncio.run(run())


def task_model(factory, task):
    config = load_task(task)
    version, source, documentation = render_official_task_prompt(config)
    tools = ({'icl_task_geometry_kind': 'hang_mugs'} if task == 'hang_mugs'
             else {'icl_pour_variant': 'R'})
    return factory(**config.get('harness_overrides', {}), **tools, task_note=config['task_note'],
                   official_task_documentation_version=version,
                   official_task_documentation_source=source,
                   official_task_prompt=documentation)


def test_hang_successful_measurement_over_http_and_websocket(model_factory):
    model = task_model(model_factory, 'hang_mugs')
    points = {'handle_center': (.005, 0, 0), 'handle_left': (-.005, 0, 0),
              'handle_right': (.015, 0, 0), 'peg_tip': (0, 0, 0),
              'peg_base': (0, 0, .05)}

    def project(point, camera_x):
        x, y, z = point
        return [.5 + (x-camera_x)*100/(64*(.2-z)), .5-y*100/(48*(.2-z))]

    proposal = {'second_camera': 'cam_left_wrist', 'landmarks': {
        name: {'head': project(p, 0), 'wrist': project(p, .04)}
        for name, p in points.items()}}

    def respond(payload, number):
        if number == 1:
            return call({'mode': 'measure', 'icl_task_geometry': proposal,
                         'actions': None, 'execution_note': 'Check handle and peg.'}, 'measure')
        return call({**actions(), 'mode': 'move', 'icl_task_geometry': None}, 'move')

    def exercise(client):
        client.call('update_obs', obs=observation())
        assert len(client.call('get_action')) == 1

    with provider(respond) as (endpoint, requests):
        model.endpoint = endpoint
        roundtrip(model, exercise)
    assert len(requests) == 2
    receipt = next(json.loads(x['output']) for x in requests[1]['input']
                   if x.get('type') == 'function_call_output' and x['call_id'] == 'measure')
    assert receipt['result']['status'] == 'measured'
    assert receipt['result']['moving_minus_target_m'][0] == pytest.approx(.005)
    assert receipt['result']['handle_aperture_width_m'] == pytest.approx(.02)
    assert receipt['executed'] is False and model.step == 0
    assert requests[1]['tools'][0]['parameters']['properties']['mode']['enum'] == ['move']
    assert not model.measure_pending


def synthetic_views():
    texture = np.random.default_rng(7).integers(0, 256, (512, 512), dtype=np.uint8)
    row, col = np.indices((128, 128), dtype=float)
    png, cameras, marks = {}, {}, {}
    angles = np.linspace(0, 2*np.pi, 24, endpoint=False)
    circle = np.c_[.025*np.cos(angles), .025*np.sin(angles), np.full(24, .95)]
    for name, native, x in [('head', 'cam_head', 0), ('wrist_l', 'cam_left_wrist', -.12),
                            ('wrist_r', 'cam_right_wrist', .12)]:
        world_x = x+(col-64)*.6/100
        world_y = -(row-64)*.6/100
        image = cv2.remap(texture, ((world_x+1)*200).astype('float32'),
                          ((world_y+1)*200).astype('float32'), cv2.INTER_LINEAR)
        pixels = np.c_[64+(circle[:, 0]-x)*100/.45, 64-circle[:, 1]*100/.45]
        cv2.polylines(image, [np.rint(pixels).astype('int32')], True, 255, 1)
        transform = np.diag([1., -1., -1., 1.])
        transform[:3, 3] = [x, 0, 1.4]
        png[native] = cv2.imencode('.png', image)[1].tobytes()
        cameras[native] = {'intrinsics': [[100, 0, 64], [0, 100, 64], [0, 0, 1]],
                           'extrinsics_world': transform.tolist(), 'size': [128, 128]}
        marks[name] = pixels.tolist()
    return {'png': png, 'cameras': cameras}, marks


class RecordingAPI:
    """Synthetic actuator boundary; every consumed step is sent through WS."""
    icl_pour_numerics_root = ICL_POUR_NUMERICS_ROOT
    over = False

    def __init__(self, client, views):
        self.client, self.views = client, views
        self.env = SimpleNamespace(take_action_cnt=[0])
        self.receipts = []
        self.arms = {tag: SimpleNamespace(home_joints=np.zeros(6), q=np.zeros(6), g=1.)
                     for tag in ('left', 'right')}
        for arm in self.arms.values():
            arm.joints = lambda arm=arm: arm.q.copy()
            arm.gripper = lambda arm=arm: arm.g
            arm.tcp = lambda: np.eye(4)

    def validate_variant(self, variant):
        assert variant == 'R'

    def sync_commanded_state(self):
        pass

    def arm(self, tag):
        return self.arms[tag]

    def observe(self):
        return self.views

    def sim_time_left(self):
        return (100-self.env.take_action_cnt[0])/25

    def _receipt(self, value):
        self.receipts.append(value)

    def obs(self):
        value = observation(self.env.take_action_cnt[0])
        for tag, arm in self.arms.items():
            value['state'][f'{tag}_arm_joint_state'] = arm.q.tolist()
            value['state'][f'{tag}_ee_joint_state'] = [arm.g]
        meta = value['astra_meta']
        meta['wrist_calibration_context']['sample']['state'] = deepcopy(value['state'])
        if self.env.take_action_cnt[0] == 0:
            meta['head_calibration_context']['initial_sample']['state'] = deepcopy(value['state'])
        return value

    def hold(self, steps):
        for _ in range(steps):
            self.env.take_action_cnt[0] += 1
            obs = self.obs()
            obs['astra_meta']['executed_action'] = {
                k: v for k, v in obs['state'].items() if k.endswith('joint_state')}
            obs['astra_meta']['controller_event'] = {'type': 'icl_pour_native_joint_step'}
            self.client.call('update_obs', obs=obs)
        return True

    def run(self, sequences):
        for tag, seq in sequences.items():
            self.arms[tag].q = seq[-1].copy()
        return self.hold(max(map(len, sequences.values())))

    def set_gripper(self, arm, value):
        arm.g = value
        return self.hold(8)


def test_four_pour_tools_over_http_websocket_and_native_bridge(model_factory):
    model = task_model(model_factory, 'pour_balls_into_vase')
    views, marks = synthetic_views()
    geometry = dict(source=[-.2, 0, .85], destination=[.2, 0, .95], radius=.035,
                    depth=.08, opening=.025, exterior=.05, neck=.03, neck_depth=.06)
    phases = ['approach', 'grasp', 'carry', 'pour', 'flow_hold', 'restore', 'place',
              'release', 'withdraw', 'home']
    compiled = [dict(phase=p, arm='left', value=0 if p == 'grasp' else 1,
                     steps=8 if p in ('grasp', 'release') else 1,
                     sequence=None if p in ('grasp', 'release', 'flow_hold') else np.zeros((1, 6)))
                for p in phases]

    def respond(payload, number):
        names = [t['name'] for t in payload['tools']]
        assert all('icl_pour_'+x in names for x in ('measure_table', 'measure_rim', 'plan_route', 'execute_route'))
        if number == 5:
            return call({**actions(), 'actions': [[0.] * 6 + [1.] + [0.] * 6 + [1.]]}, 'resume')
        name, args = {
            1: ('measure_table', {'refresh': None}),
            2: ('measure_rim', {'views': json.dumps(marks), 'zmin': .9, 'zmax': 1.,
                                'tolerance': None, 'snap': 0}),
            3: ('plan_route', {'geometry': json.dumps(geometry)}),
            4: ('execute_route', {}),
        }[number]
        if number == 4:
            previous = next(json.loads(x['output']) for x in payload['input']
                            if x.get('type') == 'function_call_output' and x['call_id'] == 'tool-3')
            args['plan_id'] = previous['result']['plan_id']
        return {'type': 'function_call', 'name': 'icl_pour_'+name,
                'call_id': f'tool-{number}', 'arguments': json.dumps(args)}

    def exercise(client):
        api = RecordingAPI(client, views)
        bridge = ICLPourNativeMessageBridge(api, variant='R')
        client.call('update_obs', obs=api.obs())
        for number, command in enumerate(('measure-table', 'measure-rim', 'plan-route', 'execute-route'), 1):
            envelope = client.call('get_action')
            assert envelope['command'] == command
            receipt = bridge.handle(envelope)
            assert receipt['exit_code'] == 0, receipt
            if number < 4:
                assert receipt['start_step'] == receipt['end_step'] == 0
            if number == 1:
                assert receipt['result']['table_z'] == pytest.approx(.8, abs=.002)
            elif number == 2:
                assert receipt['result']['radius_m'] == pytest.approx(.025, abs=.001)
            elif number == 4:
                assert receipt['result']['completed_stages'] == phases
                assert receipt['result']['capture_verified'] is None
                assert receipt['end_step'] == sum(c['steps'] for c in compiled)
                assert not api.pour_route_plans
            client.call('notify_icl_pour_result', obs={k: receipt[k] for k in
                        ('call_id', 'start_step', 'end_step', 'result', 'exit_code')})
        assert len(client.call('get_action')) == 1
        assert model._icl_pour_pending is None
        assert len(model.ledger) == api.env.take_action_cnt[0]

    with provider(respond) as (endpoint, requests), patch.object(
            search, 'plan', return_value=(compiled, {'arm': 'left'})) as compiler:
        model.endpoint = endpoint
        roundtrip(model, exercise)
    assert len(requests) == 5
    compiler.assert_called_once()
