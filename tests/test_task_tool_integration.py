"""Exercise merged task contracts and their real policy transport on loopback."""
import asyncio
from copy import deepcopy
import json
from unittest.mock import patch

import pytest

from roboicl.config import load_task, render_official_task_prompt, task_names
from roboicl.paths import configure_imports
from roboicl.policy.dialogue_policy import DialogueConfig, Model
from roboicl.policy.icl_task_geometry import ICL_TASK_PURPOSE
from roboicl.rollout import _rpc_timeout_s
from roboicl.run import check
from test_visual_feedback import observation, actions, call, response


@pytest.fixture
def model_factory(tmp_path, monkeypatch):
    def create(native_images=False, **overrides):
        config = tmp_path / 'harness.json'
        config.write_text(json.dumps({
            'predict_horizon': 1, 'execute_horizon': 1,
            'feedback_frames': 1, 'cache_mode': 'omit', **overrides,
        }))
        for key, value in {'ASTRA_API_KEY': 'offline', 'ASTRA_LOG_DIR': str(tmp_path),
                           'ASTRA_DEMO_MANIFEST': '', 'ASTRA_HARNESS_CONFIG': str(config)}.items():
            monkeypatch.setenv(key, value)
        model = Model({})
        model.update_obs(observation(scale=10 if native_images else 1))
        return model
    return create


@pytest.mark.parametrize('task_note', [False, True])
def test_all_tasks_compose_with_opt_in_notes(tmp_path, monkeypatch, task_note):
    monkeypatch.delenv('ROBOICL_TASK_GEOMETRY', raising=False)
    monkeypatch.delenv('ROBOICL_POUR_VARIANT', raising=False)
    layouts = tmp_path / 'Assets/Eval_Layout/RoboDojo/arx_x5/0'
    layouts.mkdir(parents=True)
    assert len(task_names()) == 42
    for task in task_names():
        (layouts / f'{task}_0.json').write_text('{}')
        _, _, config, _, _ = check(task, 0, 0, 0, 'standard', data_root=tmp_path,
                                  task_note=task_note)
        assert config['task_note'] == (load_task(task)['task_note'].strip() if task_note else '')
        assert config['icl_task_geometry_kind'] == ''
        assert config['icl_pour_variant'] == ''
        holder = type('Config', (), config)()
        assert _rpc_timeout_s(holder) == 120


@pytest.mark.parametrize('task', ['hang_mugs', 'pour_balls_into_vase'])
@pytest.mark.parametrize('enabled', [False, True])
def test_runner_tool_opt_in_reaches_model_payload(task, enabled, tmp_path, monkeypatch, model_factory):
    monkeypatch.delenv('ROBOICL_TASK_GEOMETRY', raising=False)
    monkeypatch.delenv('ROBOICL_POUR_VARIANT', raising=False)
    if enabled:
        key, value = (('ROBOICL_TASK_GEOMETRY', 'hang_mugs') if task == 'hang_mugs'
                      else ('ROBOICL_POUR_VARIANT', 'R'))
        monkeypatch.setenv(key, value)
    layouts = tmp_path / 'Assets/Eval_Layout/RoboDojo/arx_x5/0'
    layouts.mkdir(parents=True)
    (layouts / f'{task}_0.json').write_text('{}')
    _, _, config, _, _ = check(task, 0, 0, 0, 'standard', data_root=tmp_path)
    model = model_factory(native_images=True, **config)
    payload = model.build_payload()
    names = {tool['name'] for tool in payload['tools']}
    props = payload['tools'][0]['parameters']['properties']
    if task == 'pour_balls_into_vase' and enabled:
        assert names == {'act', 'icl_pour_measure_table', 'icl_pour_measure_rim',
                         'icl_pour_plan_route', 'icl_pour_execute_route'}
    else:
        assert names == {'act'}
    assert ('mode' in props) == (task == 'hang_mugs' and enabled)
    assert ('icl_task_geometry' in props) == (task == 'hang_mugs' and enabled)
    texts = [part['text'] for item in payload['input'] for part in item.get('content', [])
             if part.get('type') == 'input_text']
    assert not any('TASK NOTE:\n' in text for text in texts)
    assert _rpc_timeout_s(model.dialogue_config) == (230 if task == 'pour_balls_into_vase' and enabled else 120)


def test_runner_cli_flags_enable_optional_task_tools(tmp_path, monkeypatch, model_factory):
    monkeypatch.delenv('ROBOICL_TASK_GEOMETRY', raising=False)
    monkeypatch.delenv('ROBOICL_POUR_VARIANT', raising=False)
    layouts = tmp_path / 'Assets/Eval_Layout/RoboDojo/arx_x5/0'
    layouts.mkdir(parents=True)
    for task in ('hang_mugs', 'pour_balls_into_vase', 'build_tower'):
        (layouts / f'{task}_0.json').write_text('{}')

    _, _, hang_cfg, _, _ = check(
        'hang_mugs', 0, 0, 0, 'standard', data_root=tmp_path, enable_task_geometry=True
    )
    assert hang_cfg['icl_task_geometry_kind'] == 'hang_mugs'
    assert hang_cfg['icl_pour_variant'] == ''
    hang_payload = model_factory(native_images=True, **hang_cfg).build_payload()
    assert 'mode' in hang_payload['tools'][0]['parameters']['properties']

    _, _, pour_cfg, _, _ = check(
        'pour_balls_into_vase', 0, 0, 0, 'standard', data_root=tmp_path, enable_route_tools=True
    )
    assert pour_cfg['icl_pour_variant'] == 'R'
    assert pour_cfg['icl_task_geometry_kind'] == ''
    pour_payload = model_factory(native_images=True, **pour_cfg).build_payload()
    assert {tool['name'] for tool in pour_payload['tools']} == {
        'act', 'icl_pour_measure_table', 'icl_pour_measure_rim',
        'icl_pour_plan_route', 'icl_pour_execute_route',
    }

    with pytest.raises(ValueError, match='hang_mugs'):
        check('build_tower', 0, 0, 0, 'standard', data_root=tmp_path, enable_task_geometry=True)
    with pytest.raises(ValueError, match='pour_balls_into_vase'):
        check('build_tower', 0, 0, 0, 'standard', data_root=tmp_path, enable_route_tools=True)


def test_hang_measure_then_move_uses_same_observation(model_factory):
    model = model_factory(icl_task_geometry_kind='hang_mugs')
    measure = {'mode': 'measure', 'icl_task_geometry': {}, 'actions': None,
               'execution_note': 'Check visible alignment.'}
    move = {**actions(), 'mode': 'move', 'icl_task_geometry': None}
    replies = iter([response([call(measure, 'measure')]), response([call(move, 'move')])])
    with patch.object(model, '_request', side_effect=lambda payload: next(replies)):
        result = model.get_action()
    assert len(result) == 1 and model.step == 0
    assert len(model.decisions) == 1
    receipts = [json.loads(item['output']) for item in model.messages
                if item.get('type') == 'function_call_output' and item.get('call_id') == 'measure']
    assert receipts[0]['executed'] is False
    assert receipts[0]['observation_step'] == 0
    assert not model.measure_pending


def test_hang_measure_state_clears_when_followup_request_fails(model_factory):
    model = model_factory(icl_task_geometry_kind='hang_mugs')
    measure = {'mode': 'measure', 'icl_task_geometry': {}, 'actions': None,
               'execution_note': 'Check visible alignment.'}
    with patch.object(model, '_request', side_effect=[
            response([call(measure, 'measure')]), RuntimeError('request failed')]):
        with pytest.raises(RuntimeError, match='request failed'):
            model.get_action()
    assert not model.measure_pending
    assert model.step == 0


def test_hang_tool_purpose_appears_once(model_factory):
    payload = model_factory(icl_task_geometry_kind='hang_mugs').build_payload()
    purpose = ICL_TASK_PURPOSE['hang_mugs']
    assert purpose not in payload['instructions']
    assert sum(tool.get('description', '').count(purpose) for tool in payload['tools']) == 1


def test_task_tool_contracts_cannot_be_enabled_together():
    with pytest.raises(ValueError, match='mutually exclusive'):
        DialogueConfig(icl_task_geometry_kind='hang_mugs', icl_pour_variant='R')


@pytest.mark.parametrize('task', task_names())
def test_task_note_reaches_opening_prompt_once(task, model_factory):
    config = load_task(task)
    version, source, documentation = render_official_task_prompt(config)
    model = model_factory(
        **config.get('harness_overrides', {}), task_note=config['task_note'],
        official_task_documentation_version=version,
        official_task_documentation_source=source,
        official_task_prompt=documentation,
    )
    payload = model.build_payload()
    texts = [part['text'] for item in payload['input'] for part in item.get('content', [])
             if part.get('type') == 'input_text']
    opening = next(text for text in texts if text.startswith('TASK:\n'))
    assert documentation in opening
    assert model.archive[0]['instruction'] in opening
    for requirement in config['official_task_documentation']['scoring']:
        assert requirement['condition'] in opening
    note = config['task_note'].strip()
    if note:
        assert sum(text.count(note) for text in texts) == 1
        assert opening.index('TASK NOTE:\n') < opening.index('OFFICIAL DESCRIPTION:\n')
        assert note not in payload['instructions']
    else:
        assert 'TASK NOTE:\n' not in opening


def test_pour_command_receipt_and_action_cross_real_websocket(model_factory):
    configure_imports()
    from client_server.ws.model_client import WsModelClient
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    model = model_factory(icl_pour_variant='R')
    tool = {'type': 'function_call', 'name': 'icl_pour_measure_table',
            'call_id': 'table', 'arguments': json.dumps({'refresh': None})}
    replies = iter([response([tool]), response([call(actions(), 'resume')])])

    async def roundtrip():
        server = PolicyServer(model, PolicyServerConfig(host='127.0.0.1', port=0))
        await server.start()
        port = server._server.sockets[0].getsockname()[1]
        def client_calls():
            client = WsModelClient(url=f'ws://127.0.0.1:{port}', evaluation_id='offline',
                                   trial_id='task-tools', request_timeout_s=5)
            try:
                client.call('reset')
                client.call('update_obs', obs=deepcopy(observation()))
                envelope = client.call('get_action')
                assert envelope['kind'] == 'icl_pour_command'
                assert envelope['command'] == 'measure-table'
                client.call('notify_icl_pour_result', obs={
                    'call_id': 'table', 'start_step': 0, 'end_step': 0,
                    'result': {'table_height_m': .8}, 'exit_code': 0,
                })
                commands = client.call('get_action')
                assert len(commands) == 1
                assert model._icl_pour_pending is None
            finally:
                client.close()
        try:
            with patch.object(model, '_request', side_effect=lambda payload: next(replies)):
                await asyncio.to_thread(client_calls)
        finally:
            await server.stop()
    asyncio.run(roundtrip())
