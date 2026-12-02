"""Offline regression tests for dialogue-level provider/action recovery."""

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from roboicl.policy.bounded_policy import Model as BoundedModel, RequestTransportError
from roboicl.policy.dialogue_policy import (
    DialogueConfig,
    Model,
    without_comparison_response_id,
)


def _observation(step=0, maximum=10):
    observation = {
        'instruction': 'offline recovery fixture',
        'astra_meta': {'step': step, 'max_episode_steps': maximum},
        'state': {
            'left_ee_pose': [1, 2, 3, 1, 0, 0, 0],
            'right_ee_pose': [0, 0, 1, 1, 0, 0, 0],
            'left_arm_joint_state': [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            'right_arm_joint_state': [-0.01, -0.02, -0.03, -0.04, -0.05, -0.06],
            'left_ee_joint_state': [0.4],
            'right_ee_joint_state': [0.5],
        },
        'vision': {
            name: {'color': np.full((8, 8, 3), 1, dtype=np.uint8)}
            for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
        },
    }
    camera = {
        'intrinsic_matrix': [[4.0, 0.0, 4.0], [0.0, 4.0, 4.0], [0.0, 0.0, 1.0]],
        'camera_to_environment': [[1.0, 0.0, 0.0, 0.0],
                                  [0.0, 1.0, 0.0, 0.0],
                                  [0.0, 0.0, 1.0, 1.0],
                                  [0.0, 0.0, 0.0, 1.0]],
        'shape': [8, 8, 3],
    }
    wrists = {name: deepcopy(camera)
              for name in ('cam_left_wrist', 'cam_right_wrist')}
    measured = {'left': [0.01, 0.01], 'right': [0.01, 0.01]}
    observation['astra_meta']['wrist_calibration_context'] = {
        'schema': 'robodojo.live_wrist_calibration.v1',
        'source': 'TEST_RUNTIME',
        'reference_step': step,
        'cameras': wrists,
        'sample': {'step': step, 'state': observation['state'],
                   'cameras': wrists, 'gripper_joint_positions_m': measured},
        'gripper_joint_positions_m': measured,
    }
    if step == 0:
        observation['astra_meta']['head_calibration_context'] = {
            'source': 'TEST_RUNTIME',
            'head_reference': camera,
            'initial_sample': {'step': 0, 'state': observation['state'],
                               'head': camera},
            'camera_source': 'synthetic test calibration',
        }
    return observation


class DialogueRecoveryTests(unittest.TestCase):
    def test_cache_provider_capabilities_are_independent(self):
        config = DialogueConfig(
            provider_prompt_cache_options=False,
            provider_prompt_cache_breakpoints=False,
        )

        self.assertFalse(config.provider_prompt_cache_options)
        self.assertFalse(config.provider_prompt_cache_breakpoints)
        self.assertEqual(config.cache_mode, 'implicit')

    def test_pool_cache_keeps_key_without_options_or_breakpoints(self):
        config_path = Path(self.directory.name) / 'pool-harness.json'
        config_path.write_text(json.dumps({
            'predict_horizon': 3,
            'execute_horizon': 3,
            'feedback_frames': 1,
            'cache_mode': 'implicit',
            'provider_prompt_cache_options': False,
            'provider_prompt_cache_breakpoints': False,
        }), encoding='utf-8')
        environment = {**self.environment, 'ASTRA_HARNESS_CONFIG': str(config_path)}
        with patch.dict(os.environ, environment, clear=False):
            model = Model({})
            model.update_obs(_observation())
            payload = model.build_payload()

        self.assertIn('prompt_cache_key', payload)
        self.assertNotIn('prompt_cache_options', payload)
        self.assertNotIn('prompt_cache_breakpoint', json.dumps(payload))

    def test_provider_timeout_is_derived_from_the_single_rpc_budget(self):
        from roboicl.policy.dialogue_policy import DialogueConfig
        from roboicl.timeouts import MAX_ACTION_RPC_TIMEOUT_S, provider_request_timeout_s

        config = DialogueConfig()
        self.assertFalse(hasattr(config, 'request_timeout_s'))
        self.assertEqual(MAX_ACTION_RPC_TIMEOUT_S, 120.0)
        self.assertEqual(provider_request_timeout_s(), 105.0)
        self.assertEqual(config.max_transport_attempts, 1)
        self.assertEqual(config.max_action_corrections, 0)
        self.assertEqual(config.max_consecutive_provider_failures, 5)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='roboicl-dialogue-recovery-')
        self.addCleanup(self.directory.cleanup)
        config_path = Path(self.directory.name) / 'harness.json'
        config_path.write_text(json.dumps({
            'predict_horizon': 3,
            'execute_horizon': 3,
            'feedback_frames': 1,
            'max_transport_attempts': 1,
            'max_action_corrections': 0,
            'cache_mode': 'omit',
        }), encoding='utf-8')
        self.environment = {
            'ASTRA_API_KEY': 'offline',
            'ASTRA_LOG_DIR': self.directory.name,
            'ASTRA_DEMO_MANIFEST': '',
            'ASTRA_HARNESS_CONFIG': str(config_path),
        }

    def _model(self):
        with patch.dict(os.environ, self.environment, clear=False):
            model = Model({})
            model.update_obs(_observation())
        return model

    def test_comparison_repair_deep_copies_and_removes_the_field(self):
        payload = {
            'input': [],
            'prompt_cache_options': {
                'mode': 'implicit',
                'comparison_response_id': 'stale-id',
            },
        }
        original = deepcopy(payload)

        repaired, removed = without_comparison_response_id(payload)

        self.assertTrue(removed)
        self.assertEqual(payload, original)
        self.assertNotIn('comparison_response_id', repaired['prompt_cache_options'])
        self.assertEqual(repaired['prompt_cache_options']['mode'], 'implicit')

    def test_comparison_repair_is_sent_only_after_payload_changes(self):
        model = object.__new__(Model)
        model.dialogue_config = type('Config', (), {'max_transport_attempts': 2})()
        model.returned_reasoning_items = []
        model.reasoning_replay_disabled = False
        model.live_memory = None
        model.turns = 0
        model.max_seconds = None
        model.pending_reserved_tokens = 10
        model.budget_poisoned = True
        model.api_mode = 'responses'
        model.stable_prefix_hash = 'offline'
        model.cache_reported_responses = 0
        model.cache_hit_responses = 0
        model.cache_input_tokens = 0
        model.cache_read_tokens = 0
        model.cache_write_tokens = 0
        model._log = Mock()
        payload = {
            'input': [],
            'prompt_cache_options': {'comparison_response_id': 'stale-id'},
        }
        response = {
            'usage': {
                'input_tokens': 2,
                'input_tokens_details': {'cached_tokens': 0},
            },
        }
        failure = RequestTransportError(
            'stale cache hint', retryable=True,
            error_code='invalid_comparison_response_id',
            recovery='drop_comparison_response_id', max_attempts=2,
        )

        with patch.object(BoundedModel, '_request', side_effect=[failure, response]) as request:
            self.assertIs(model._request(payload), response)

        self.assertEqual(request.call_count, 2)
        first_payload = request.call_args_list[0].args[0]
        second_payload = request.call_args_list[1].args[0]
        self.assertEqual(first_payload, payload)
        self.assertIn('comparison_response_id', first_payload['prompt_cache_options'])
        self.assertNotIn('comparison_response_id', second_payload['prompt_cache_options'])
        self.assertFalse(model.budget_poisoned)

    def test_missing_comparison_field_forbids_identical_retry(self):
        model = object.__new__(Model)
        model.dialogue_config = type('Config', (), {'max_transport_attempts': 3})()
        model.returned_reasoning_items = []
        model.reasoning_replay_disabled = False
        model.live_memory = None
        model.turns = 0
        model.pending_reserved_tokens = 10
        model._log = Mock()
        failure = RequestTransportError(
            'stale cache hint', retryable=True,
            recovery='drop_comparison_response_id', max_attempts=2,
        )

        with patch.object(BoundedModel, '_request', side_effect=failure) as request:
            with self.assertRaises(RequestTransportError):
                model._request({'input': [], 'prompt_cache_options': {'mode': 'implicit'}})

        self.assertEqual(request.call_count, 1)

    def test_transient_failure_is_not_retried_on_same_observation(self):
        model = object.__new__(Model)
        model.dialogue_config = type('Config', (), {'max_transport_attempts': 3})()
        model.returned_reasoning_items = []
        model.reasoning_replay_disabled = False
        model.live_memory = None
        model.turns = 0
        model.pending_reserved_tokens = 10
        model._log = Mock()
        failure = RequestTransportError(
            'timeout', retryable=True, error_code='timeout', retry_after_s=30,
        )

        with patch.object(BoundedModel, '_request', side_effect=failure) as request, \
                patch('roboicl.policy.dialogue_policy.time.sleep') as sleep:
            with self.assertRaises(RequestTransportError):
                model._request({'input': []})

        self.assertEqual(request.call_count, 1)
        sleep.assert_not_called()

    def test_transport_failure_returns_one_step_observed_state_hold(self):
        model = self._model()

        def fail(_payload):
            model.budget_poisoned = True
            raise RequestTransportError('timeout', retryable=True, error_code='timeout')

        with patch.object(model, '_request', side_effect=fail):
            hold = model.get_action()

        self.assertEqual(len(hold), 1)
        np.testing.assert_allclose(hold[0]['left_arm_joint_state'],
                                   _observation()['state']['left_arm_joint_state'])
        np.testing.assert_allclose(hold[0]['right_arm_joint_state'],
                                   _observation()['state']['right_arm_joint_state'])
        np.testing.assert_allclose(hold[0]['left_ee_joint_state'], [0.4])
        np.testing.assert_allclose(hold[0]['right_ee_joint_state'], [0.5])
        self.assertTrue(model.pending['local_safety_hold'])
        self.assertFalse(model.budget_poisoned)

    def test_sixth_consecutive_provider_failure_raises_without_hold(self):
        model = self._model()
        model.consecutive_provider_failures = 5

        with self.assertRaisesRegex(RuntimeError, 'more than 5 consecutive'):
            model._provider_failure_hold('timeout')

        self.assertIsNone(model.pending)
        self.assertEqual(model.local_safety_holds, 0)

    def test_valid_action_chunk_clears_provider_failure_streak(self):
        model = self._model()
        model.consecutive_provider_failures = 4
        row = [0.0] * 14
        row[6], row[13] = 0.4, 0.5
        response = {'output': [{
            'type': 'function_call', 'name': 'act', 'call_id': 'recovered',
            'arguments': json.dumps({
                'actions': [row, row, row],
                'execution_note': 'provider recovered',
            }),
        }]}

        with patch.object(model, '_request', return_value=response):
            actions = model.get_action()

        self.assertEqual(len(actions), 3)
        self.assertEqual(model.consecutive_provider_failures, 0)

    def test_malformed_action_calls_return_hold_instead_of_ending_episode(self):
        row = [0.0] * 14
        cases = {
            'zero_act': [],
            'multiple_act': [
                {'type': 'function_call', 'name': 'act', 'call_id': 'one',
                 'arguments': json.dumps({'actions': [row], 'execution_note': 'one'})},
                {'type': 'function_call', 'name': 'act', 'call_id': 'two',
                 'arguments': json.dumps({'actions': [row], 'execution_note': 'two'})},
            ],
            'non_act': [
                {'type': 'function_call', 'name': 'other', 'call_id': 'other',
                 'arguments': '{}'},
            ],
            'empty_call_id': [
                {'type': 'function_call', 'name': 'act', 'call_id': ' ',
                 'arguments': json.dumps({'actions': [row], 'execution_note': 'empty'})},
            ],
            'reused_call_id': [
                {'type': 'function_call', 'name': 'act', 'call_id': 'reused',
                 'arguments': json.dumps({'actions': [row], 'execution_note': 'reused'})},
            ],
        }
        for name, outputs in cases.items():
            with self.subTest(name=name):
                model = self._model()
                if name == 'reused_call_id':
                    model.seen_call_ids.add('reused')
                with patch.object(model, '_request', return_value={'output': outputs}):
                    hold = model.get_action()
                self.assertEqual(len(hold), 1)
                self.assertTrue(model.pending['local_safety_hold'])
                self.assertEqual(model.decisions, [])


if __name__ == '__main__':
    unittest.main()
