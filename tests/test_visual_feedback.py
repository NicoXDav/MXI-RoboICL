"""Opt-in geometry must preserve legacy actions and reject stale/invalid evidence."""
from copy import deepcopy
import importlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import threading
import unittest
from types import SimpleNamespace
import urllib.error
from unittest.mock import patch

import numpy as np

from roboicl.policy.dialogue_policy import DialogueConfig, Model
from roboicl.policy.bounded_policy import RequestTransportError
from roboicl.policy.astra_policy import CAMERAS


def observation(step=0, scale=1):
    state = {
        'left_ee_pose': [-.12, 0, 0, 1, 0, 0, 0],
        'right_ee_pose': [-.12, 0, 0, 1, 0, 0, 0],
        'left_arm_joint_state': [0] * 6, 'right_arm_joint_state': [0] * 6,
        'left_ee_joint_state': [.4], 'right_ee_joint_state': [.5],
    }
    cameras = {}
    for name, x in zip(CAMERAS, [0., .04, -.04]):
        transform = np.eye(4); transform[:3, 3] = [x, 0., .2]
        cameras[name] = {'intrinsic_matrix': [[100 * scale, 0, 32 * scale], [0, 100 * scale, 24 * scale], [0, 0, 1]],
                         'camera_to_environment': transform.tolist(), 'shape': [48 * scale, 64 * scale, 3]}
    wrists = {name: deepcopy(cameras[name]) for name in CAMERAS if name != 'cam_head'}
    meta = {
        'wrist_calibration_context': {
            'schema': 'robodojo.live_wrist_calibration.v1', 'source': 'TEST_RUNTIME',
            'reference_step': step, 'cameras': wrists,
            'sample': {'step': step, 'state': deepcopy(state), 'cameras': wrists},
        },
    }
    if step == 0:
        meta['head_calibration_context'] = {
            'source': 'TEST_RUNTIME', 'head_reference': cameras['cam_head'],
            'initial_sample': {'step': 0, 'state': deepcopy(state), 'head': cameras['cam_head']},
            'camera_source': 'synthetic test calibration',
        }
    return {'instruction': 'Move the visible object.',
            'astra_meta': {'step': step, 'max_episode_steps': 100,
                **meta,
                'camera_calibration_context': {'source': 'TEST_RUNTIME', 'observation_step': step,
                    'robot_state': deepcopy(state), 'cameras': cameras}},
            'state': state,
            'vision': {name: {'color': np.full((48 * scale, 64 * scale, 3), 100, np.uint8)} for name in CAMERAS}}


def call(args, call_id='act-1'):
    return {'type': 'function_call', 'call_id': call_id, 'name': 'act',
            'arguments': json.dumps(args)}


def message(value):
    return {'type': 'message', 'role': 'assistant',
            'content': [{'type': 'output_text', 'text': json.dumps(value)}]}


def response(output):
    return {'id': 'offline-response', 'status': 'completed', 'output': output,
            'usage': {'input_tokens': 2, 'output_tokens': 3}}


def actions():
    return {'actions': [[0.] * 6 + [.4] + [0.] * 6 + [.5]], 'execution_note': 'approach'}


class VisualFeedbackTests(unittest.TestCase):
    def model(self, observation_value=None, **overrides):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        cfg = {'predict_horizon': 1, 'execute_horizon': 1, 'feedback_frames': 1,
               'cache_mode': 'omit', **overrides}
        p = Path(tmp.name) / 'harness.json'; p.write_text(json.dumps(cfg))
        env = {'ASTRA_API_KEY': 'offline', 'ASTRA_LOG_DIR': tmp.name,
               'ASTRA_DEMO_MANIFEST': '', 'ASTRA_HARNESS_CONFIG': str(p)}
        try:
            with patch.dict(os.environ, env):
                m = Model({})
        except TypeError as exc:
            self.fail(f'Opt-in configuration is not implemented: {exc}')
        m.update_obs(observation_value or observation()); return m

    def module(self, name):
        try:
            return importlib.import_module('roboicl.policy.' + name)
        except ModuleNotFoundError as exc:
            self.fail(f'Feature module is missing: {exc}')

    def test_disabled_preserves_act_schema_and_original_images(self):
        m = self.model(); payload = m.build_payload()
        self.assertEqual(set(payload['tools'][0]['parameters']['properties']), {'actions', 'execution_note'})
        self.assertEqual(payload['tool_choice'], {'type': 'function', 'name': 'act'})
        self.assertNotIn('view_specs', m._observations([0])[0]['text'])

    def test_head_projects_current_centres_without_changing_raw_RGB_or_act(self):
        m = self.model(include_head_gripper_projection=True)
        raw = deepcopy(m.archive[0]['images'])
        parts = m._observations([0])
        blocks = [json.loads(p['text']) for p in parts if p['type'] == 'input_text' and p['text'].startswith('{')]
        head = next(x['head_gripper_projection'] for x in blocks if 'head_gripper_projection' in x)
        self.assertAlmostEqual(head['arms']['left']['uv'][0], 47.)
        self.assertAlmostEqual(head['arms']['left']['uv'][1], 24.)
        self.assertEqual(m.archive[0]['images'], raw)
        self.assertEqual(set(m._tools()[0]['parameters']['properties']), {'actions', 'execution_note'})
        m._observations([0]); self.assertEqual(m.visual.geometry_counts['head_projection_calls'], 1)

    def test_triangulation_reconstructs_hand_derived_point_and_rejects_bad_pixels(self):
        geometry = self.module('camera_geometry'); obs = observation()
        views = geometry.prepare_views(obs['astra_meta']['camera_calibration_context'], obs['state'],
            {name: self.module('astra_policy').image_url(obs['vision'][name]['color']) for name in CAMERAS},
            step=0, image_profile='thumbnail_jpeg', image_layout='separate')
        loc = self.module('localization_request')
        req = {'type': 'localization_request', 'observation_id': 'live-0', 'target': 'visible tip',
               'pixels': {'cam_head': [32, 24], 'cam_left_wrist': [12, 24]}}
        result = loc.triangulate(req, views)
        np.testing.assert_allclose(result['point_environment_m'], [0, 0, 0], atol=1e-9)
        self.assertFalse(result['semantic_identity_verified'])
        req['pixels']['cam_head'] = [-1, 24]
        with self.assertRaisesRegex(ValueError, 'bounds'):
            loc.triangulate(req, views)

    def test_localization_JSON_then_original_act_is_charged_with_no_robot_step(self):
        m = self.model(include_conditional_triangulation=True)
        payload = m.build_payload(); obs_id = m.visual.observation_id(0)
        query = {'type': 'localization_request', 'observation_id': obs_id, 'target': 'visible tip',
                 'pixels': {'cam_head': [32, 24], 'cam_left_wrist': [12, 24]}}
        replies = iter([response([message(query)]), response([call(actions())])]); wires = []
        def provider(req, **kwargs):
            wires.append(json.loads(req.data)); return io.BytesIO(json.dumps(next(replies)).encode())
        with patch('roboicl.policy.bounded_policy.open_with_deadline', side_effect=provider):
            commands = m.get_action()
        self.assertEqual(len(commands), 1); self.assertEqual(m.step, 0)
        self.assertEqual(m.request_count, 2)
        self.assertEqual(wires[0]['tool_choice'], 'auto')
        self.assertEqual(wires[1]['tool_choice'], {'type': 'function', 'name': 'act'})
        self.assertEqual([x['name'] for x in wires[0]['tools']], ['act'])
        self.assertIn('localization_result', json.dumps(wires[1]['input']))
        self.assertEqual(m.visual.geometry_counts['triangulation_ok'], 1)

    def test_stale_localization_is_rejected_then_act_can_continue(self):
        m = self.model(include_conditional_triangulation=True); m.build_payload()
        query = {'type': 'localization_request', 'observation_id': 'another-episode', 'target': 'tip',
                 'pixels': {'cam_head': [32, 24], 'cam_left_wrist': [12, 24]}}
        replies = iter([response([message(query)]), response([call(actions())])])
        with patch.object(m, '_request', side_effect=lambda p: next(replies)):
            commands = m.get_action()
        self.assertEqual(len(commands), 1)
        self.assertEqual(m.visual.geometry_counts['triangulation_ok'], 0)
        self.assertIn('stale_observation', json.dumps(m.messages))

    def test_depth_act_requires_current_identity_and_valid_nonempty_estimates(self):
        m = self.model(require_depth_estimates=True); m.build_payload()
        schema = m._tools()[0]['parameters']
        self.assertEqual(set(schema['required']), {'actions', 'execution_note', 'observation_id', 'depth_estimates'})
        args = {**actions(), 'observation_id': m.visual.observation_id(0), 'depth_estimates': [
            {'object': 'visible object', 'camera': 'cam_head', 'pixel_uv': [32, 24], 'depth_m': 1.}]}
        with patch.object(m, '_request', return_value=response([call(args)])):
            self.assertEqual(len(m.get_action()), 1)
        self.assertEqual(m.decisions[-1]['depth_estimates'], args['depth_estimates'])

    def test_invalid_depth_never_dispatches_the_model_action(self):
        for change in ({'depth_m': 0}, {'depth_m': True}, {'depth_m': float('nan')},
                       {'camera': 'depth'}, {'pixel_uv': [64, 24]}, {'extra': 1}):
            with self.subTest(change=change):
                m = self.model(require_depth_estimates=True); m.build_payload()
                item = {'object': 'object', 'camera': 'cam_head', 'pixel_uv': [32, 24], 'depth_m': 1., **change}
                args = {**actions(), 'observation_id': m.visual.observation_id(0), 'depth_estimates': [item]}
                with patch.object(m, '_request', return_value=response([call(args)])):
                    hold = m.get_action()
                self.assertEqual(m.decisions, [])
                self.assertIn('local_safety_hold', m.pending)
                self.assertEqual(len(hold), 1)

    def test_depth_refusal_ends_without_motion_or_fabricated_estimates(self):
        m = self.model(require_depth_estimates=True); m.build_payload()
        refusal = {'type': 'depth_unavailable', 'observation_id': m.visual.observation_id(0),
                   'reason': 'current target is occluded'}
        with patch.object(m, '_request', return_value=response([message(refusal)])):
            with self.assertRaisesRegex(RuntimeError, 'depth_unavailable'):
                m.get_action()
        self.assertIsNone(m.pending); self.assertEqual(m.decisions, [])

    def test_depth_mode_preserves_supported_64_step_action_tensor(self):
        m = self.model(require_depth_estimates=True, predict_horizon=64, execute_horizon=64)
        m.build_payload()
        row = [.001234567]*6 + [.4] + [.001234567]*6 + [.5]
        args = {'actions': [row]*64, 'execution_note': 'bounded 64-step prediction',
                'observation_id': m.visual.observation_id(0), 'depth_estimates': [
                    {'object': 'target', 'camera': 'cam_head', 'pixel_uv': [32, 24], 'depth_m': .2}]}
        self.assertGreater(len(json.dumps(args)), 8192)
        with patch.object(m, '_request', return_value=response([call(args)])):
            commands = m.get_action()
        self.assertEqual(len(commands), 64)
        self.assertNotIn('local_safety_hold', m.pending)

    def test_only_three_profiles_compose_with_main_and_keep_native_tile_coordinates(self):
        from roboicl.config import load_profile, load_task
        root = Path(__file__).resolve().parents[1]
        profiles = root / 'configs/experimental/visual_feedback'
        self.assertEqual({p.stem for p in profiles.glob('*.json')}, {'depth', 'tri', 'headtri'})
        for name in ('depth', 'tri', 'headtri'):
            profile = load_profile(profiles / (name+'.json'))
            for task in ('insert_tubes', 'fill_pen_holder', 'fill_egg_holder'):
                with self.subTest(profile=name, task=task):
                    harness = json.loads((root/'configs/shared_harness.json').read_text())
                    harness.update(profile['harness_overrides'])
                    harness.update(load_task(task).get('harness_overrides', {}))
                    harness.update(predict_horizon=profile['task_horizons'][task],
                                   execute_horizon=profile['task_horizons'][task])
                    # Exercise native current views with LIVE boundary packing enabled.
                    harness['compress_live'] = True
                    obs = observation()
                    for camera in CAMERAS:
                        obs['vision'][camera]['color'] = np.full((480,640,3), 100, np.uint8)
                        item = obs['astra_meta']['camera_calibration_context']['cameras'][camera]
                        item.update(shape=[480,640,3], intrinsic_matrix=[[1000,0,320],[0,1000,240],[0,0,1]])
                        if camera != 'cam_head':
                            wrist = obs['astra_meta']['wrist_calibration_context']
                            wrist['cameras'][camera] = deepcopy(item)
                            wrist['sample']['cameras'][camera] = deepcopy(item)
                    head = obs['astra_meta']['camera_calibration_context']['cameras']['cam_head']
                    obs['astra_meta']['head_calibration_context'] = {
                        'source': 'TEST_RUNTIME', 'head_reference': head,
                        'initial_sample': {'step':0,'state':obs['state'],'head':head}, 'camera_source':'offline fixture'}
                    m = self.model(observation_value=obs, **harness)
                    payload = m.build_payload()
                    current = json.loads(m._observations([0])[0]['text'])
                    self.assertEqual(current['max_episode_steps'], 100)
                    self.assertEqual(current['view_specs']['cam_head']['size_wh'], [640,480])
                    self.assertEqual(current['view_specs']['cam_head']['layout_offset_uv'], [640,0])
                    schema = payload['tools'][0]['parameters']['properties']
                    self.assertEqual('depth_estimates' in schema, name=='depth')
                    self.assertEqual(m.dialogue_config.include_head_gripper_projection, name=='headtri')
                    self.assertIn('Before grasping, identify', payload['instructions'])
                    if name != 'depth':
                        self.assertEqual(set(schema), {'actions','execution_note'})
                    if name == 'headtri':
                        images = [x for x in m._observations([0]) if x['type']=='input_image']
                        self.assertEqual(self.module('head_camera_prompt').image_size(images[0]['image_url']), (1920,480))

    def test_capture_refreshes_wrist_camera_pose_without_depth_or_robot_actions(self):
        geometry = self.module('camera_geometry'); obs = observation()
        class Camera:
            def __init__(self, x): self.x = x
            def get_world_pose(self, camera_axes): return np.array([self.x+10,20,.2]), np.array([1,0,0,0])
            def get_intrinsics_matrix(self, device): return np.array([[100,0,32],[0,100,24],[0,0,1]])
            def get_resolution(self): return [64,48]
        cameras = [Camera(0),Camera(.04),Camera(-.04)]
        env = SimpleNamespace(num_envs=1,
            camera_manager=SimpleNamespace(camera_names=[list(CAMERAS)],cameras=[cameras],
                get_camera_intrinsics=lambda camera_id, env_id: np.array([[100,0,32],[0,100,24],[0,0,1]])),
            robot_manager=SimpleNamespace(scene=SimpleNamespace(env_origins=[np.array([10,20,0])])) )
        first = geometry.capture_camera_calibration(env, obs, 0)
        self.assertAlmostEqual(first['cameras']['cam_left_wrist']['camera_to_environment'][0][3], .04)
        cameras[1].x = .06
        second = geometry.capture_camera_calibration(env, obs, 1)
        self.assertAlmostEqual(second['cameras']['cam_left_wrist']['camera_to_environment'][0][3], .06)
        self.assertEqual(second['observation_step'], 1)
        self.assertEqual(set(second), {'source','observation_step','robot_state','cameras'})

    def test_response_for_replaced_observation_cannot_dispatch_old_action(self):
        m = self.model(include_conditional_triangulation=True)
        def replaced(payload):
            m.update_obs(observation(1))
            return response([call(actions(), 'obsolete-act')])
        with patch.object(m, '_request', side_effect=replaced):
            m.get_action()
        self.assertEqual(m.decisions, [])
        self.assertIn('local_safety_hold', m.pending)
        self.assertNotIn('obsolete-act', m.seen_call_ids)

    def test_TRAIN_calibration_cannot_be_used_as_current_LIVE_geometry(self):
        obs = observation()
        obs['astra_meta']['camera_calibration_context']['source'] = 'TRAIN'
        m = self.model(observation_value=obs, include_conditional_triangulation=True)
        views = m.visual.render(0)['views']
        self.assertTrue(all(v.get('calibration_status') == 'unavailable' for v in views.values()))

    def test_geometry_rejects_parallel_behind_camera_and_mismatched_calibration(self):
        geometry = self.module('camera_geometry'); loc = self.module('localization_request')
        obs = observation(); images = {name: self.module('astra_policy').image_url(obs['vision'][name]['color']) for name in CAMERAS}
        context = obs['astra_meta']['camera_calibration_context']
        views = geometry.prepare_views(context, obs['state'], images, step=0,
                                       image_profile='thumbnail_jpeg', image_layout='separate')
        base = {'type': 'localization_request', 'observation_id': 'current', 'target': 'tip'}
        for pixels in ({'cam_head': [32, 24], 'cam_left_wrist': [32, 24]},
                       {'cam_head': [32, 24], 'cam_left_wrist': [52, 24]}):
            with self.subTest(pixels=pixels), self.assertRaises(ValueError):
                loc.triangulate({**base, 'pixels': pixels}, views)
        wrong = deepcopy(context); wrong['observation_step'] = 1
        with self.assertRaisesRegex(ValueError, 'source observation'):
            geometry.prepare_views(wrong, obs['state'], images, step=0,
                                   image_profile='thumbnail_jpeg', image_layout='separate')

    def test_malformed_plain_query_is_rejected_without_aborting_episode(self):
        for value in ([], 'invalid', None):
            with self.subTest(value=value):
                m = self.model(include_conditional_triangulation=True)
                replies = iter([response([message(value)]), response([call(actions())])])
                with patch.object(m, '_request', side_effect=lambda p: next(replies)):
                    commands = m.get_action()
                self.assertEqual(len(commands), 1)
                self.assertEqual(len(m.decisions), 1)
                self.assertEqual(m.visual.geometry_counts['triangulation_ok'], 0)

    def test_duplicate_JSON_keys_and_repeat_query_do_not_execute_robot_actions(self):
        loc = self.module('localization_request')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            loc.strict_json('{"depth_m":1,"depth_m":2}')
        m = self.model(include_conditional_triangulation=True); m.build_payload()
        q = {'type': 'localization_request', 'observation_id': m.visual.observation_id(0),
             'target': 'tip', 'pixels': {'cam_head': [32, 24], 'cam_left_wrist': [12, 24]}}
        responses = iter([response([message(q)]), response([message(q)])])
        with patch.object(m, '_request', side_effect=lambda p: next(responses)):
            m.get_action()
        self.assertEqual(m.visual.geometry_counts['triangulation_attempts'], 1)
        self.assertEqual(m.decisions, [])
        self.assertIn('local_safety_hold', m.pending)

    def test_depth_rejects_empty_and_old_episode_declarations(self):
        for stale, estimates in ((False, []), (True, [{'object': 'target', 'camera': 'cam_head',
                                 'pixel_uv': [32, 24], 'depth_m': .2}])):
            with self.subTest(stale=stale):
                m = self.model(require_depth_estimates=True); m.build_payload()
                args = {**actions(), 'observation_id': 'old' if stale else m.visual.observation_id(0),
                        'depth_estimates': estimates}
                with patch.object(m, '_request', return_value=response([call(args)])):
                    m.get_action()
                self.assertEqual(m.decisions, [])
                self.assertIn('local_safety_hold', m.pending)

    def test_real_HTTP_402_is_fatal_and_does_not_issue_a_second_POST(self):
        m = self.model(require_depth_estimates=True)
        error = urllib.error.HTTPError('https://offline.invalid', 402, 'quota', {},
                                       io.BytesIO(b'{"error":{"code":"insufficient_quota"}}'))
        with patch('roboicl.policy.bounded_policy.open_with_deadline', side_effect=error):
            with self.assertRaises(RequestTransportError):
                m.get_action()
            count = m.request_count
            with self.assertRaises(RequestTransportError):
                m.get_action()
        self.assertEqual(count, 1); self.assertEqual(m.request_count, 1)
        self.assertIsNone(m.pending)

    def test_depth_observation_identity_changes_across_steps_and_episode_resets(self):
        m = self.model(require_depth_estimates=True)
        first = m.visual.observation_id(0)
        m.update_obs(observation(1))
        self.assertNotEqual(m.visual.observation_id(1), first)
        m.reset(); m.update_obs(observation())
        self.assertNotEqual(m.visual.observation_id(0), first)

    def test_train_head_overlay_uses_checked_TRAIN_camera_and_keeps_reference_bytes(self):
        from roboicl.policy.train_tool_reference import tool_reference_messages
        m = self.model(include_head_gripper_projection=True)
        images = deepcopy(m.archive[0]['images']); state = m.archive[0]['state']
        demo = {'sha256': 'train-sha', 'examples': [{
            'frame': 0, 'result_frame': 1, 'action_tensor': actions()['actions'],
            'action_step_interval_inclusive': [0, 0], 'state': state, 'result_state': state,
            'head_image': images['cam_head'], 'prompt_images': images}]}
        report = {'passed': True, 'source_sha256': 'train-sha',
                  'head_reference': observation()['astra_meta']['camera_calibration_context']['cameras']['cam_head']}
        try:
            messages = tool_reference_messages(demo, [], m._convert_tensor, report,
                                               include_head_gripper_projection=True)
        except TypeError as exc:
            self.fail(f'TRAIN Head projection is missing: {exc}')
        block = next(json.loads(part['text'])['head_gripper_projection']
                     for part in messages[0]['content'] if part.get('type') == 'input_text'
                     and 'head_gripper_projection' in part.get('text', ''))
        self.assertEqual(block['source'], 'TRAIN')
        self.assertAlmostEqual(block['arms']['left']['uv'][0], 47.)
        self.assertEqual(demo['examples'][0]['prompt_images'], images)
        self.assertNotEqual(next(p['image_url'] for p in messages[0]['content'] if p['type'] == 'input_image'), images['cam_head'])

    def test_common_manipulation_guidance_is_opt_in_and_shared_with_all_variants(self):
        default = self.model()
        model = self.model(include_manipulation_guidance=True)
        self.assertNotIn('Before grasping, identify', default.base_prompt)
        self.assertIn('Before grasping, identify', model.base_prompt)
        self.assertEqual(default._tools(), model._tools())

    def test_late_transport_failure_can_recover_on_new_observation_without_replaying_act(self):
        m = self.model(include_conditional_triangulation=True); m.request_timeout_s = .05
        release = threading.Event(); self.addCleanup(release.set)
        attempts = []
        def provider(req, **kwargs):
            attempts.append(json.loads(req.data))
            if len(attempts) == 1:
                release.wait(.3)
                raise TimeoutError('late transport timeout')
            return io.BytesIO(json.dumps(response([call(actions(), 'recovered-act')])).encode())
        with patch('roboicl.policy.bounded_policy.open_with_deadline', side_effect=provider):
            m.get_action(); release.set()
            self.assertTrue(m.visual_http.pending['done'].wait(1))
            obs = observation(1); obs['astra_meta']['executed_action'] = {
                'left_arm_joint_state': [0]*6, 'right_arm_joint_state': [0]*6,
                'left_ee_joint_state': [.4], 'right_ee_joint_state': [.5]}
            m.update_obs(obs); m.request_timeout_s = 1.
            commands = m.get_action()
        self.assertEqual(len(commands), 1)
        self.assertEqual(m.request_count, 2)
        self.assertEqual(m.decisions[-1]['step'], 1)
        self.assertEqual(m.pending['call_id'], 'recovered-act')

    def test_shared_deadline_quarantines_late_act_and_prevents_overlapping_POST(self):
        m = self.model(include_conditional_triangulation=True); m.request_timeout_s = .12
        m.build_payload()
        query = {'type': 'localization_request', 'observation_id': m.visual.observation_id(0),
                 'target': 'visible tip', 'pixels': {'cam_head': [32, 24], 'cam_left_wrist': [12, 24]}}
        release = threading.Event(); finished = threading.Event(); wires = []
        self.addCleanup(release.set)
        def provider(req, **kwargs):
            wires.append(json.loads(req.data))
            if len(wires) == 1:
                time.sleep(.04)
                return io.BytesIO(json.dumps(response([message(query)])).encode())
            try:
                release.wait(.35)
                return io.BytesIO(json.dumps(response([call(actions(), 'late-act')])).encode())
            finally:
                finished.set()
        with patch('roboicl.policy.bounded_policy.open_with_deadline', side_effect=provider):
            started = time.monotonic(); m.get_action()
            self.assertLess(time.monotonic()-started, .25)
            self.assertEqual(m.decisions, [])
            self.assertIn('local_safety_hold', m.pending)
            old_request_count = m.request_count
            next_obs = observation(1); next_obs['astra_meta']['executed_action'] = {
                'left_arm_joint_state': [0]*6, 'right_arm_joint_state': [0]*6,
                'left_ee_joint_state': [.4], 'right_ee_joint_state': [.5]}
            m.update_obs(next_obs); m.get_action()
            self.assertEqual(m.request_count, old_request_count)
            self.assertNotIn('late-act', m.seen_call_ids)
            release.set(); self.assertTrue(finished.wait(1))

    def test_opt_in_flags_reject_non_booleans_and_mixed_depth_tri_mode(self):
        for key in ('include_head_gripper_projection', 'include_conditional_triangulation', 'require_depth_estimates'):
            with self.subTest(key=key):
                try:
                    DialogueConfig(**{key: 1})
                except TypeError as exc:
                    self.fail(f'Missing feature configuration: {exc}')
                except ValueError:
                    pass
                else:
                    self.fail('Non-boolean flag accepted')
        with self.assertRaises(ValueError):
            DialogueConfig(require_depth_estimates=True, include_conditional_triangulation=True)


if __name__ == '__main__': unittest.main()
