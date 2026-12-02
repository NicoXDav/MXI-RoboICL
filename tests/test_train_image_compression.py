"""Regression checks for opt-in TRAIN-only causal boundary packing."""
import base64
from copy import deepcopy
import hashlib
from io import BytesIO
import json
import unittest

import numpy as np
from PIL import Image

from roboicl.policy.astra_policy import CAMERAS, image_url
from roboicl.policy.dialogue_policy import DialogueConfig, Model
from roboicl.policy.train_image_compression import (
    TRAIN_BOUNDARY_LOWER_Y_OFFSET,
    TRAIN_BOUNDARY_SIZE_WH,
    TRAIN_BOUNDARY_TRIPTYCH_SIZE_WH,
    TRAIN_COMPRESSION_GUIDANCE,
)
from roboicl.policy.train_tool_reference import tool_reference_messages


def _images(value):
    return {
        camera: image_url(np.full((480, 640, 3), value + index, dtype=np.uint8))
        for index, camera in enumerate(CAMERAS)
    }


def _state():
    return {
        'left_arm_joint_state': [0.0] * 6,
        'left_ee_joint_state': [0.5],
        'left_ee_pose': [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
        'right_arm_joint_state': [0.0] * 6,
        'right_ee_joint_state': [0.5],
        'right_ee_pose': [-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
    }


def _calibrations():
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
    return {name: deepcopy(camera) for name in CAMERAS}


def _observation(frame, value):
    images = _images(value)
    return {
        'frame': frame,
        'state': _state(),
        'head_image': images['cam_head'],
        'prompt_images': images,
    }


def _demo(starts):
    observations = {}

    def observation(frame):
        if frame not in observations:
            observations[frame] = _observation(frame, 20 + frame * 5)
        return deepcopy(observations[frame])

    examples = []
    for start, end in starts:
        example = observation(start)
        result = observation(end)
        example.update({
            'action_tensor': [[0.0] * 14 for _ in range(end - start)],
            'action_step_interval_inclusive': [start, end - 1],
            'result_frame': end,
            'result_state': result['state'],
            'result_prompt_images': result['prompt_images'],
        })
        examples.append(example)
    terminal = observation(starts[-1][1])
    return {
        'sha256': 'offline-test-source',
        'total_frames': terminal['frame'] + 1,
        'examples': examples,
        'terminal_observation': terminal,
    }


def _messages(demo, **options):
    observations = {}
    for example in demo['examples']:
        observations[example['frame']] = example['state']
        observations[example['result_frame']] = example['result_state']
    terminal = demo.get('terminal_observation')
    if terminal is not None:
        observations[terminal['frame']] = terminal['state']
    rows = []
    for frame, robot_state in sorted(observations.items()):
        cameras = _calibrations()
        digest = hashlib.sha256(json.dumps(
            {'state': robot_state, 'cameras': cameras}, sort_keys=True,
            allow_nan=False).encode()).hexdigest()
        rows.append({'frame': frame, 'cameras': cameras,
                     'inputs_sha256': digest})
    return tool_reference_messages(
        demo, [{'type': 'input_text', 'text': 'TASK'}],
        lambda rows, state: [{} for _ in rows],
        {'observation_calibrations': rows},
        cameras=CAMERAS, image_profile='native_jpeg', image_detail='original',
        image_layout='triptych', include_result_observations=True, **options,
    )


def _image_parts(messages):
    return [part for item in messages for part in item.get('content', [])
            if part.get('type') == 'input_image']


def _without_images(messages):
    value = deepcopy(messages)
    for item in value:
        if isinstance(item.get('content'), list):
            item['content'] = [part for part in item['content']
                               if part.get('type') != 'input_image']
    return value


def _image_size(part):
    raw = base64.b64decode(part['image_url'].split(',', 1)[1], validate=True)
    with Image.open(BytesIO(raw)) as picture:
        return picture.size


class TrainImageCompressionTests(unittest.TestCase):
    def test_guidance_defines_collage_coordinate_mapping(self):
        self.assertEqual(TRAIN_BOUNDARY_TRIPTYCH_SIZE_WH, (1920, 480))
        self.assertEqual(TRAIN_BOUNDARY_LOWER_Y_OFFSET, 576)
        self.assertEqual(TRAIN_BOUNDARY_SIZE_WH, (1920, 1056))
        self.assertIn('subtract the collage offsets before applying a camera K',
                      TRAIN_COMPRESSION_GUIDANCE)
        self.assertIn('head uv_collage=uv_tile+[640,0]', TRAIN_COMPRESSION_GUIDANCE)
        self.assertIn('head uv_collage=uv_tile+[640,576]', TRAIN_COMPRESSION_GUIDANCE)
        self.assertIn('separator is y=[480,576)', TRAIN_COMPRESSION_GUIDANCE)
        self.assertIn('[640,576,1280,1056)', TRAIN_COMPRESSION_GUIDANCE)

    def test_default_false_preserves_legacy_messages_exactly(self):
        demo = _demo([(0, 2), (5, 7)])

        implicit = _messages(demo)
        explicit = _messages(demo, compress_train=False)

        self.assertEqual(DialogueConfig().compress_train, False)
        self.assertEqual(implicit, explicit)

    def test_gap_boundaries_are_paired_without_changing_text_or_tool_history(self):
        demo = _demo([(0, 2), (5, 7), (10, 12)])
        legacy = _messages(demo)
        packed = _messages(demo, compress_train=True)

        self.assertEqual(len(_image_parts(legacy)), 6)
        self.assertEqual(len(_image_parts(packed)), 4)
        self.assertEqual(_without_images(legacy), _without_images(packed))
        self.assertEqual(
            [_image_size(part) for part in _image_parts(packed)],
            [(1920, 480), TRAIN_BOUNDARY_SIZE_WH, TRAIN_BOUNDARY_SIZE_WH, (1920, 480)],
        )
        gap_text = ''.join(
            part.get('text', '') for item in packed for part in item.get('content', [])
        )
        self.assertIn('"omitted_action_interval":[2,5]', gap_text)
        self.assertIn('"omitted_action_interval":[7,10]', gap_text)

    def test_shared_adjacent_boundary_is_deduplicated_without_a_collage(self):
        packed = _messages(_demo([(0, 2), (2, 4)]), compress_train=True)

        self.assertEqual(len(_image_parts(packed)), 3)
        self.assertEqual(
            [_image_size(part) for part in _image_parts(packed)],
            [(1920, 480)] * 3,
        )

    def test_distinct_true_terminal_is_paired_with_the_last_result(self):
        demo = _demo([(0, 2), (5, 7)])
        demo['terminal_observation'] = _observation(9, 120)
        demo['total_frames'] = 10

        packed = _messages(demo, compress_train=True)

        self.assertEqual(len(_image_parts(packed)), 3)
        self.assertEqual(
            [_image_size(part) for part in _image_parts(packed)],
            [(1920, 480), TRAIN_BOUNDARY_SIZE_WH, TRAIN_BOUNDARY_SIZE_WH],
        )
        gap_text = ''.join(
            part.get('text', '') for item in packed for part in item.get('content', [])
        )
        self.assertIn('"omitted_action_interval":[7,9]', gap_text)

    def test_native_triptych_compression_contract_is_accepted(self):
        config = DialogueConfig(
            feedback_frames=1,
            feedback_cameras=CAMERAS,
            demo_cameras=CAMERAS,
            image_profile='native_jpeg',
            image_detail='original',
            image_layout='triptych',
            train_result_observations=True,
            compress_train=True,
        )

        self.assertTrue(config.compress_train)

    def test_payload_metrics_accepts_boundary_collages_only_when_opted_in(self):
        packed = _messages(_demo([(0, 2), (5, 7), (10, 12)]), compress_train=True)
        config = DialogueConfig(
            feedback_frames=1,
            feedback_cameras=CAMERAS,
            demo_cameras=CAMERAS,
            image_profile='native_jpeg',
            image_detail='original',
            image_layout='triptych',
            train_result_observations=True,
            compress_train=True,
        )
        policy = object.__new__(Model)
        policy.dialogue_config = config
        policy.max_output = 4096

        metrics = policy.payload_metrics({'input': packed})

        self.assertEqual(metrics['image_count'], 4)

    def test_compression_rejects_non_triptych_contracts(self):
        with self.assertRaisesRegex(ValueError, 'compress_train requires'):
            DialogueConfig(compress_train=True)


if __name__ == '__main__':
    unittest.main()
