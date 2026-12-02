"""Regression checks for opt-in fixed-anchor LIVE boundary packing."""
import base64
from copy import deepcopy
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from roboicl.policy.anchored_cache import annotate_anchored_breakpoints, observation_end
from roboicl.policy.astra_policy import CAMERAS, image_url
from roboicl.policy.boundary_image_compression import (
    BOUNDARY_SIZE_WH,
    boundary_compression_guidance,
)
from roboicl.policy.dialogue_policy import DialogueConfig, Model
from roboicl.policy.image_budget import anchored_image_budget
from roboicl.policy.observation_images import camera_input_parts, image_encoding
from roboicl.policy.trajectory_memory import LiveTrajectoryMemory


def _source_images(value):
    return {
        camera: image_url(np.full((480, 640, 3), value + index, dtype=np.uint8))
        for index, camera in enumerate(CAMERAS)
    }


def _observation(step):
    state = {
        'observation_step': step,
        'current_step': step,
        'max_episode_steps': 100,
        'remaining_episode_steps': 100 - step,
        'robot_state': {},
    }
    content = [{'type': 'input_text', 'text': json.dumps(state)}]
    content.extend(camera_input_parts(
        step, _source_images(10 + step), CAMERAS,
        profile='native_jpeg', detail='original', image_layout='triptych',
    ))
    content.append(observation_end(step))
    return {'role': 'user', 'content': content}


def _robot_state():
    return {
        'left_arm_joint_state': [0.0] * 6,
        'left_ee_joint_state': [0.5],
        'left_ee_pose': [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
        'right_arm_joint_state': [0.0] * 6,
        'right_ee_joint_state': [0.5],
        'right_ee_pose': [-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
    }


def _runtime_observation(step):
    observation = {
        'instruction': 'offline compression integration fixture',
        'astra_meta': {'step': step, 'max_episode_steps': 100},
        'state': _robot_state(),
        'vision': {
            camera: {'color': np.full((480, 640, 3), 100 + step + index,
                                      dtype=np.uint8)}
            for index, camera in enumerate(CAMERAS)
        },
    }
    camera = {
        'intrinsic_matrix': [[300.0, 0.0, 320.0],
                             [0.0, 300.0, 240.0],
                             [0.0, 0.0, 1.0]],
        'camera_to_environment': [[1.0, 0.0, 0.0, 0.0],
                                  [0.0, 1.0, 0.0, 0.0],
                                  [0.0, 0.0, 1.0, 1.0],
                                  [0.0, 0.0, 0.0, 1.0]],
        'shape': [480, 640, 3],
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


def _demo_manifest():
    observations = {}

    def at(frame):
        if frame not in observations:
            images = _source_images(30 + frame)
            observations[frame] = {
                'frame': frame,
                'state': _robot_state(),
                'head_image': images['cam_head'],
                'prompt_images': images,
            }
        return deepcopy(observations[frame])

    examples = []
    action = [0.0] * 14
    action[6] = action[13] = 0.5
    for start in (0, 2, 4, 6, 8):
        end = start + 1
        example = at(start)
        result = at(end)
        example.update({
            'action_tensor': [deepcopy(action)],
            'action_step_interval_inclusive': [start, start],
            'result_frame': end,
            'result_state': result['state'],
            'result_prompt_images': result['prompt_images'],
        })
        examples.append(example)
    terminal = at(9)
    return {
        'task': 'fill_pen_holder',
        'instruction': 'offline compression integration fixture',
        'variant': 'train_action_chunks_world_ee_delta_v1',
        'action_space': 'ee_delta',
        'delta_frame': 'world',
        'frequency': 25,
        'sha256': 'offline-compression-source',
        'total_frames': 10,
        'prompt_image_encoding': image_encoding('native_jpeg', 'original', 'triptych'),
        'examples': examples,
        'terminal_observation': terminal,
    }


def _train_report(demo):
    camera = {
        'intrinsic_matrix': [[300.0, 0.0, 320.0],
                             [0.0, 300.0, 240.0],
                             [0.0, 0.0, 1.0]],
        'camera_to_environment': [[1.0, 0.0, 0.0, 0.0],
                                  [0.0, 1.0, 0.0, 0.0],
                                  [0.0, 0.0, 1.0, 1.0],
                                  [0.0, 0.0, 0.0, 1.0]],
        'shape': [480, 640, 3],
    }
    observations = {}
    for example in demo['examples']:
        observations[example['frame']] = example['state']
        observations[example['result_frame']] = example['result_state']
    terminal = demo['terminal_observation']
    observations[terminal['frame']] = terminal['state']
    rows = []
    for frame, state in sorted(observations.items()):
        cameras = {name: deepcopy(camera) for name in CAMERAS}
        binding = hashlib.sha256(json.dumps(
            {'state': state, 'cameras': cameras}, sort_keys=True,
            allow_nan=False).encode()).hexdigest()
        rows.append({'frame': frame, 'cameras': cameras,
                     'inputs_sha256': binding})
    return {
        'passed': True,
        'source_sha256': demo['sha256'],
        'profile': {'frame': 'environment_origin',
                    'train_camera_convention': 'camera_to_world_usd'},
        'head_reference': deepcopy(camera),
        'observation_calibrations': rows,
        'chunks': [],
    }


def _call_items(call_id):
    return [
        {'type': 'function_call', 'call_id': call_id, 'name': 'act',
         'arguments': json.dumps({'actions': [[0.0] * 14], 'execution_note': call_id})},
        {'type': 'function_call_output', 'call_id': call_id,
         'output': json.dumps({'executed_steps': 1})},
    ]


def _memory(compress_live=None):
    options = ({'compress_live': compress_live}
               if compress_live is not None else {})
    memory = LiveTrajectoryMemory(4, retain_latest=True, **options)
    memory.configure(100)  # Fixed anchors: 0, 25, 50; fourth slot is latest.
    memory.capture(0, 10, _call_items('fixed-a'), summary={'id': 'fixed-a'})
    memory.capture(12, 15, _call_items('omitted-a'), summary={'id': 'omitted-a'})
    memory.capture(20, 30, _call_items('fixed-b'), summary={'id': 'fixed-b'})
    memory.capture(30, 35, _call_items('omitted-b'), summary={'id': 'omitted-b'})
    memory.capture(40, 45, _call_items('latest-1'), summary={'id': 'latest-1'})
    return memory


def _image_parts(messages):
    return [part for item in messages for part in item.get('content', [])
            if part.get('type') == 'input_image']


def _image_size(part):
    raw = base64.b64decode(part['image_url'].split(',', 1)[1], validate=True)
    with Image.open(BytesIO(raw)) as picture:
        return picture.size


def _image_array(part):
    raw = base64.b64decode(part['image_url'].split(',', 1)[1], validate=True)
    with Image.open(BytesIO(raw)) as picture:
        return np.asarray(picture.convert('RGB'))


def _without_compression_pixels(messages):
    value = deepcopy(messages)
    for item in value:
        content = item.get('content')
        if not isinstance(content, list):
            continue
        item['content'] = [
            part for part in content
            if part.get('type') != 'input_image'
            and not (part.get('type') == 'input_text'
                     and part.get('text', '').startswith('<BOUNDARY_IMAGE_END '))
        ]
    return value


def _observation_images_by_step(messages):
    result = {}
    for item in messages:
        content = item.get('content')
        if item.get('role') != 'user' or not isinstance(content, list):
            continue
        step = None
        for part in content:
            if part.get('type') != 'input_text':
                continue
            try:
                value = json.loads(part.get('text', ''))
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and type(value.get('observation_step')) is int:
                step = value['observation_step']
        if step is not None:
            result[step] = [part for part in content if part.get('type') == 'input_image']
    return result


class LiveImageCompressionTests(unittest.TestCase):
    def test_default_false_preserves_rendered_messages_exactly(self):
        implicit = _memory().render(_observation(0), 45, _observation)
        explicit = _memory(False).render(_observation(0), 45, _observation)

        self.assertFalse(DialogueConfig().compress_live)
        self.assertEqual(implicit, explicit)

    def test_only_fixed_to_fixed_gap_is_packed(self):
        legacy, legacy_frontier = _memory(False).render_with_frontier(
            _observation(0), 45, _observation,
        )
        packed, packed_frontier = _memory(True).render_with_frontier(
            _observation(0), 45, _observation,
        )

        self.assertEqual(legacy_frontier, packed_frontier)
        self.assertEqual(_without_compression_pixels(legacy),
                         _without_compression_pixels(packed))
        self.assertEqual(len(_image_parts(legacy)), 6)
        self.assertEqual(len(_image_parts(packed)), 5)
        self.assertEqual(
            sorted(_image_size(part) for part in _image_parts(packed)),
            [(1920, 480)] * 4 + [BOUNDARY_SIZE_WH],
        )
        observations = _observation_images_by_step(packed)
        self.assertEqual(observations[10], [])
        self.assertEqual(observations[20], [])
        self.assertEqual(_image_size(observations[30][0]), (1920, 480))
        self.assertEqual(_image_size(observations[40][0]), (1920, 480))
        self.assertEqual(_image_size(observations[45][0]), (1920, 480))

        gaps = [item for item in packed if item.get('role') == 'user'
                and any('<TRAJECTORY_GAP>' in part.get('text', '')
                        for part in item.get('content', []))]
        self.assertEqual(len(gaps), 2)
        self.assertEqual([_image_size(part) for part in gaps[0]['content']
                          if part.get('type') == 'input_image'], [BOUNDARY_SIZE_WH])
        self.assertFalse(any(part.get('type') == 'input_image'
                             for part in gaps[1]['content']))
        first_gap_text = gaps[0]['content'][0]['text']
        self.assertIn('"omitted_action_interval":[10,20]', first_gap_text)
        self.assertIn('unrecorded_interval', first_gap_text)
        self.assertIn('omitted-a', first_gap_text)

    def test_adjacent_fixed_chunks_share_native_endpoint_without_collage(self):
        memory = LiveTrajectoryMemory(
            4, retain_latest=True, compress_live=True,
        )
        memory.configure(40)  # Fixed anchors: 0, 10, 20.
        memory.capture(0, 10, _call_items('fixed-a'))
        memory.capture(10, 20, _call_items('fixed-b'))

        rendered = memory.render(_observation(0), 20, _observation)

        self.assertEqual(len(_image_parts(rendered)), 3)
        self.assertEqual([_image_size(part) for part in _image_parts(rendered)],
                         [(1920, 480)] * 3)
        self.assertNotIn('<TRAJECTORY_GAP>', json.dumps(rendered))

    def test_collage_pixels_use_documented_native_tile_offsets(self):
        rendered = _memory(True).render(_observation(0), 45, _observation)
        collage = next(part for part in _image_parts(rendered)
                       if _image_size(part) == BOUNDARY_SIZE_WH)
        pixels = _image_array(collage)

        samples = [
            # Upper step 10: left wrist, head, right wrist.
            ((240, 320), 21), ((240, 960), 20), ((240, 1600), 22),
            # Lower step 20 starts at y=576.
            ((816, 320), 31), ((816, 960), 30), ((816, 1600), 32),
        ]
        for (y, x), expected in samples:
            with self.subTest(y=y, x=x):
                self.assertLessEqual(
                    int(np.max(np.abs(pixels[y, x].astype(int) - expected))), 2,
                )

    def test_rolling_latest_replacement_remains_native_and_drops_old_call(self):
        memory = _memory(True)
        memory.capture(45, 47, _call_items('latest-2'), summary={'id': 'latest-2'})

        rendered = memory.render(_observation(0), 47, _observation)

        call_ids = [item['call_id'] for item in rendered
                    if item.get('type') == 'function_call']
        self.assertEqual(call_ids, ['fixed-a', 'fixed-b', 'latest-2'])
        observations = _observation_images_by_step(rendered)
        self.assertEqual(_image_size(observations[45][0]), (1920, 480))
        self.assertEqual(_image_size(observations[47][0]), (1920, 480))
        self.assertEqual(sum(_image_size(part) == BOUNDARY_SIZE_WH
                             for part in _image_parts(rendered)), 1)

    def test_full_fixed_schedule_matches_k_plus_two_image_bound(self):
        memory = _memory(True)
        memory.capture(45, 55, _call_items('fixed-c'), summary={'id': 'fixed-c'})
        memory.capture(65, 70, _call_items('latest-2'), summary={'id': 'latest-2'})

        rendered = memory.render(_observation(0), 70, _observation)

        self.assertEqual(len(_image_parts(rendered)), memory.count + 2)
        self.assertEqual(sum(_image_size(part) == BOUNDARY_SIZE_WH
                             for part in _image_parts(rendered)), 2)
        observations = _observation_images_by_step(rendered)
        self.assertEqual(_image_size(observations[55][0]), (1920, 480))
        self.assertEqual(_image_size(observations[65][0]), (1920, 480))
        self.assertEqual(_image_size(observations[70][0]), (1920, 480))

    def test_compressed_stable_prefix_accepts_text_cache_breakpoints(self):
        rendered, stable_length = _memory(True).render_with_frontier(
            _observation(0), 45, _observation,
        )

        positions = annotate_anchored_breakpoints(rendered, 0, stable_length)

        self.assertTrue(positions)
        for index in range(stable_length):
            content = rendered[index].get('content')
            if rendered[index].get('role') == 'user' and content:
                self.assertEqual(content[-1]['type'], 'input_text')

    def test_retry_tail_follows_native_current_observation_unchanged(self):
        tail = _call_items('rejected-retry')

        rendered = _memory(True).render(
            _observation(0), 45, _observation, tail=tail,
        )

        self.assertEqual(rendered[-len(tail):], tail)
        observations = _observation_images_by_step(rendered)
        self.assertEqual(_image_size(observations[45][0]), (1920, 480))

    def test_payload_validator_accepts_mixed_native_and_live_collage(self):
        rendered = _memory(True).render(_observation(0), 45, _observation)
        config = DialogueConfig(
            feedback_frames=1,
            feedback_cameras=CAMERAS,
            demo_cameras=CAMERAS,
            image_profile='native_jpeg',
            image_detail='original',
            image_layout='triptych',
            live_anchor_count=4,
            live_retain_latest=True,
            compress_live=True,
        )
        policy = object.__new__(Model)
        policy.dialogue_config = config
        policy.max_output = 4096

        metrics = policy.payload_metrics({'input': rendered})

        self.assertEqual(metrics['image_count'], 5)
        policy.dialogue_config = DialogueConfig(
            feedback_frames=1,
            feedback_cameras=CAMERAS,
            demo_cameras=CAMERAS,
            image_profile='native_jpeg',
            image_detail='original',
            image_layout='triptych',
            live_anchor_count=4,
            live_retain_latest=True,
            compress_live=False,
        )
        with self.assertRaises(ValueError):
            policy.payload_metrics({'input': rendered})

    def test_configuration_and_budget_contract(self):
        config = DialogueConfig(
            feedback_frames=1,
            feedback_cameras=CAMERAS,
            demo_cameras=CAMERAS,
            image_profile='native_jpeg',
            image_detail='original',
            image_layout='triptych',
            live_anchor_count=12,
            live_retain_latest=True,
            compress_live=True,
        )
        self.assertTrue(config.compress_live)
        with self.assertRaisesRegex(ValueError, 'compress_live requires'):
            DialogueConfig(compress_live=True)

        budget = anchored_image_budget(
            25, 12, CAMERAS, 'triptych',
            retain_latest=True, compress_live=True,
        )
        self.assertEqual(budget['live_max_images'], 14)
        self.assertEqual(budget['max_total_images'], 39)

    def test_shared_guidance_covers_native_and_collage_coordinates_once(self):
        guidance = boundary_compression_guidance(
            compress_train=True, compress_live=True,
        )

        self.assertEqual(guidance.count('causal boundary packing is enabled'), 1)
        self.assertIn('rolling LIVE latest chunk', guidance)
        self.assertIn('native 1920x480 triptych', guidance)
        self.assertIn('head uv_image=uv_tile+[640,0]', guidance)
        self.assertIn('head uv_collage=uv_tile+[640,576]', guidance)
        self.assertIn('separator is y=[480,576)', guidance)

    def test_train_and_live_compression_share_one_consistent_request(self):
        with tempfile.TemporaryDirectory(prefix='roboicl-compress-both-') as directory:
            root = Path(directory)
            demo_path = root / 'demo.json'
            config_path = root / 'harness.json'
            demo = _demo_manifest()
            demo_path.write_text(json.dumps(demo), encoding='utf-8')
            config_path.write_text(json.dumps({
                'predict_horizon': 1,
                'execute_horizon': 1,
                'feedback_frames': 1,
                'feedback_cameras': list(CAMERAS),
                'demo_cameras': list(CAMERAS),
                'image_profile': 'native_jpeg',
                'image_detail': 'original',
                'image_layout': 'triptych',
                'train_result_observations': True,
                'compress_train': True,
                'compress_live': True,
                'live_anchor_count': 4,
                'live_retain_latest': True,
                'cache_mode': 'implicit',
                'rolling_history_cache': True,
            }), encoding='utf-8')
            environment = {
                'ASTRA_API_KEY': 'offline',
                'ASTRA_LOG_DIR': directory,
                'ASTRA_DEMO_MANIFEST': str(demo_path),
                'ASTRA_HARNESS_CONFIG': str(config_path),
            }
            with patch.dict(os.environ, environment, clear=False), patch(
                    'roboicl.policy.train_reference_checks.verify_training_manifest',
                    return_value=_train_report(demo)):
                model = Model({})
                model.update_obs(_runtime_observation(0))
                endpoints = {
                    example['result_frame']: {
                        'frame': example['result_frame'],
                        'state': example['result_state'],
                        'prompt_images': example['result_prompt_images'],
                    }
                    for example in model.demo['examples']
                }
                with patch(
                    'roboicl.policy.train_endpoint_observations.result_observations',
                    return_value=endpoints,
                ):
                    model._initialize()
                fixed_prefix = deepcopy(model.messages[:model.fixed_prefix_length])
                for step in (10, 20, 30, 40, 45):
                    model.update_obs(_runtime_observation(step))
                model.live_memory.capture(0, 10, _call_items('fixed-a'))
                model.live_memory.capture(12, 15, _call_items('omitted-a'))
                model.live_memory.capture(20, 30, _call_items('fixed-b'))
                model.live_memory.capture(30, 35, _call_items('omitted-b'))
                model.live_memory.capture(40, 45, _call_items('latest-1'))
                payload = model.build_payload()
                inputs = payload['input']

            self.assertEqual(
                model.prompt.count('causal boundary packing is enabled'), 1,
            )
            self.assertIn('TRAIN and fixed-LIVE', model.prompt)
            self.assertEqual(inputs[:model.fixed_prefix_length], fixed_prefix)
            train = inputs[:model.fixed_prefix_length]
            live = inputs[model.fixed_prefix_length:]
            self.assertEqual(len(_image_parts(train)), 6)
            self.assertEqual(len(_image_parts(live)), 5)
            self.assertEqual(sum(_image_size(part) == BOUNDARY_SIZE_WH
                                 for part in _image_parts(train)), 4)
            self.assertEqual(sum(_image_size(part) == BOUNDARY_SIZE_WH
                                 for part in _image_parts(live)), 1)
            self.assertEqual(
                [item['call_id'] for item in live
                 if item.get('type') == 'function_call'],
                ['fixed-a', 'fixed-b', 'latest-1'],
            )
            metrics = model.payload_metrics(payload)
            self.assertEqual(metrics['image_count'], 11)


if __name__ == '__main__':
    unittest.main()
