"""Offline checks for default observation-aligned camera geometry."""
from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from roboicl.policy.dialogue_policy import DialogueConfig, Model
from roboicl.policy.head_calibration_capture import (
    capture_camera_calibrations,
    capture_wrist_calibration,
)
from roboicl.policy.train_tool_reference import tool_reference_messages
from roboicl.policy.wrist_camera_prompt import (
    live_wrist_cameras,
    prepare_wrist_geometry,
    wrist_intrinsics_content,
)
from roboicl.run import _offline_wrist_calibration_preflight


CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
WRISTS = ('cam_left_wrist', 'cam_right_wrist')


def jpeg(width=640, height=480, value=128):
    stream = BytesIO()
    Image.new('RGB', (width, height), (value, value, value)).save(
        stream, format='JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def calibration(width=640, height=480):
    # Verified fixed camera-to-link6 mount; identity EE pose makes this also the
    # camera-to-environment transform in this synthetic observation.
    transform = [
        [-0.0000073464, 0.5000295741, -0.8660083285, 0.0848420522],
        [-0.99999999997, -0.0000036734, 0.0000063621, -0.0000002045],
        [0.0, 0.8660083285, 0.5000295741, 0.0509396809],
        [0.0, 0.0, 0.0, 1.0],
    ]
    focal = 397.041278931 * width / 640
    return {
        'intrinsic_matrix': [[focal, 0.0, width/2], [0.0, focal, height/2], [0.0, 0.0, 1.0]],
        'camera_to_environment': transform,
        'shape': [height, width, 3],
    }


def state():
    return {
        'left_arm_joint_state': [0.0] * 6,
        'left_ee_pose': [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        'left_ee_joint_state': [1.0],
        'right_arm_joint_state': [0.0] * 6,
        'right_ee_pose': [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        'right_ee_joint_state': [1.0],
    }


def context(step=0, image_size=(640, 480)):
    cameras = {name: calibration(*image_size) for name in WRISTS}
    return {
        'schema': 'robodojo.live_wrist_calibration.v1',
        'source': 'TEST_RUNTIME',
        'reference_step': step,
        'cameras': cameras,
        'sample': {'step': step, 'state': state(), 'cameras': cameras},
    }


class WristGeometryUnitTests(unittest.TestCase):
    def test_geometry_is_default_and_old_flags_are_removed(self):
        configured = DialogueConfig()
        self.assertEqual(configured.demo_cameras, CAMERAS)
        self.assertEqual(configured.feedback_cameras, CAMERAS)
        with self.assertRaisesRegex(ValueError, 'all three'):
            DialogueConfig(demo_cameras=('cam_head',))
        with self.assertRaises(TypeError):
            DialogueConfig(include_wrist_calibration=True)
        with self.assertRaises(TypeError):
            DialogueConfig(include_head_calibration=True)

    def test_native_projection_and_overlay_share_one_deterministic_result(self):
        images = {name: jpeg() for name in CAMERAS}
        block, marked = prepare_wrist_geometry(
            context()['cameras'], state(), images, 'TEST_RUNTIME', 0,
            image_profile='native_jpeg', image_layout='separate')
        value = json.loads(block['text'])['wrist_camera_geometry']
        self.assertIn('guide_overlay', value)
        self.assertTrue(value['dynamic_extrinsics'])
        left = value['cameras']['cam_left_wrist']['own_gripper_guides']
        self.assertTrue(left['nominal_grasp_center_in_image'])
        self.assertAlmostEqual(left['nominal_grasp_center_uv'][0], 320.0, delta=0.02)
        self.assertAlmostEqual(left['nominal_grasp_center_uv'][1], 296.0, delta=1.0)
        self.assertFalse(left['opening_measurement'])
        self.assertEqual(left['guide_position_source'],
                         'previous_command_mapped_and_urdf_clipped')
        self.assertIn('ee_pose_semantics', left)
        self.assertNotIn('measured_inner_pad_edges_uv', left)
        self.assertNotIn('measured_gripper_joint_positions_m', left)
        self.assertNotEqual(marked['cam_left_wrist'], images['cam_left_wrist'])
        self.assertEqual(marked['cam_head'], images['cam_head'])
        self.assertEqual(set(value['cameras']), set(WRISTS))
        with Image.open(BytesIO(base64.b64decode(
                marked['cam_left_wrist'].split(',', 1)[1]))) as picture:
            self.assertEqual(picture.size, (640, 480))

    def test_triptych_keeps_k_and_pixels_in_tile_coordinates(self):
        images = {name: jpeg() for name in CAMERAS}
        cameras = {name: calibration() for name in WRISTS}
        block, _ = prepare_wrist_geometry(
            cameras, state(), images, 'TRAIN', 4,
            image_profile='native_jpeg', image_layout='triptych')
        value = json.loads(block['text'])['wrist_camera_geometry']
        self.assertEqual(value['observation_step'], 4)
        for camera in value['cameras'].values():
            self.assertEqual(camera['pixel_coordinates'], 'camera tile before layout offset')
            self.assertEqual(camera['image_size_wh'], [640, 480])
            self.assertIn('intrinsic_matrix', camera)
        fixed_block, _ = wrist_intrinsics_content(
            [{name: cameras[name] for name in WRISTS}],
            {name: images[name] for name in WRISTS},
            image_profile='native_jpeg', image_layout='triptych')
        fixed = json.loads(fixed_block['text'])['wrist_camera_intrinsics']
        self.assertEqual(fixed['cameras']['cam_left_wrist']['pixel_coordinates'],
                         'camera tile before layout offset')
        self.assertEqual(fixed['cameras']['cam_left_wrist']['image_size_wh'], [640, 480])
        self.assertAlmostEqual(
            fixed['cameras']['cam_left_wrist']['intrinsic_matrix'][0][2], 320.0)

    def test_pad_guides_use_control_scale_and_public_urdf_limits(self):
        images = {name: jpeg() for name in CAMERAS}
        cases = (
            (0.0, 0.0, 0.000808, True),
            (0.5, 0.017, 0.034808, False),
            (1.0, 0.044, 0.088808, False),
        )
        for command, expected_joint, expected_separation, clipped in cases:
            current = state()
            current['left_ee_joint_state'] = [command]
            current['right_ee_joint_state'] = [command]
            block, _ = prepare_wrist_geometry(
                {name: calibration() for name in WRISTS}, current, images,
                'TEST_RUNTIME', 0,
                image_profile='native_jpeg', image_layout='separate')
            guide = json.loads(block['text'])['wrist_camera_geometry'][
                'cameras']['cam_left_wrist']['own_gripper_guides']
            self.assertAlmostEqual(
                guide['nominal_urdf_joint_position_each_side_m'], expected_joint)
            self.assertAlmostEqual(
                guide['nominal_inner_pad_separation_m'], expected_separation)
            self.assertEqual(guide['controller_target_clipped_to_urdf'], clipped)
            self.assertEqual(guide['guide_position_source'],
                             'previous_command_mapped_and_urdf_clipped')

    def test_measured_gripper_input_is_not_part_of_the_prompt_api(self):
        images = {name: jpeg(value=64) for name in CAMERAS}
        with self.assertRaises(TypeError):
            prepare_wrist_geometry(
                context()['cameras'], state(), images, 'TEST_RUNTIME', 0,
                image_profile='native_jpeg', image_layout='separate',
                measured_gripper_joint_positions={
                    'left': [0.01, 0.012], 'right': [0.02, 0.022]})

    def test_live_binding_rejects_stale_extrinsics(self):
        with self.assertRaisesRegex(ValueError, 'another observation'):
            live_wrist_cameras(context(step=3), 4, state())

    def test_fixed_intrinsics_are_emitted_once_and_drift_is_rejected(self):
        images = {name: jpeg() for name in WRISTS}
        cameras = context()['cameras']
        block, reference = wrist_intrinsics_content(
            [cameras, cameras], images,
            image_profile='native_jpeg', image_layout='separate')
        value = json.loads(block['text'])['wrist_camera_intrinsics']
        self.assertEqual(value['id'], reference)
        self.assertTrue(value['fixed_across_train_and_live'])
        self.assertEqual(set(value['cameras']), set(WRISTS))
        changed = json.loads(json.dumps(cameras))
        changed['cam_left_wrist']['intrinsic_matrix'][0][0] += 1.0
        with self.assertRaisesRegex(ValueError, 'intrinsics change'):
            wrist_intrinsics_content(
                [cameras, changed], images,
                image_profile='native_jpeg', image_layout='separate')

    def test_capture_uses_renderer_helper_not_core_sdk_intrinsics(self):
        cameras = []
        for _name in WRISTS:
            camera = SimpleNamespace(
                get_world_pose=Mock(return_value=(
                    np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0]))),
                get_resolution=Mock(return_value=(640, 480)),
                get_intrinsics_matrix=Mock(side_effect=AssertionError('wrong SDK path')),
            )
            cameras.append(camera)
        manager = SimpleNamespace(
            camera_names=[list(WRISTS)], cameras=[cameras],
            get_camera_intrinsics=Mock(return_value=np.array([
                [397.0, 0.0, 320.0], [0.0, 397.0, 240.0], [0.0, 0.0, 1.0]])),
        )
        env = SimpleNamespace(
            num_envs=1, camera_manager=manager,
            robot_manager=SimpleNamespace(
                scene=SimpleNamespace(
                    env_origins=[np.array([0.0, 0.0, 0.0])]),
                get_robot_by_arm_name=Mock(
                    return_value=SimpleNamespace(ee_type='gripper')),
                get_end_effector_real_val=Mock(
                    return_value={0: np.array([0.012, 0.014])}),
            ),
        )
        obs = {'vision': {name: {'color': np.zeros((480, 640, 3), dtype=np.uint8)}
                          for name in WRISTS}}
        captured = capture_camera_calibrations(env, obs, WRISTS)
        self.assertEqual(captured['cam_left_wrist']['intrinsic_matrix'][1][1], 397.0)
        captured_context = capture_wrist_calibration(
            env, {**obs, 'state': state()}, step=7)
        self.assertEqual(captured_context['reference_step'], 7)
        self.assertNotIn('gripper_joint_positions_m', captured_context)
        self.assertNotIn('gripper_joint_position_source', captured_context)
        env.robot_manager.get_end_effector_real_val.assert_not_called()
        for camera in cameras:
            camera.get_intrinsics_matrix.assert_not_called()

    def test_train_start_and_result_use_their_own_checked_calibration(self):
        images = {name: jpeg() for name in CAMERAS}
        start_state = state()
        result_state = state()
        result_state['left_ee_pose'][0] = 0.01
        cameras0 = {name: calibration() for name in CAMERAS}
        cameras1 = {name: calibration() for name in CAMERAS}
        cameras1['cam_left_wrist']['camera_to_environment'][0][3] += 0.01

        def digest(value):
            return hashlib.sha256(json.dumps(
                value, sort_keys=True, allow_nan=False).encode()).hexdigest()

        report = {'observation_calibrations': [
            {'frame': 0, 'cameras': cameras0,
             'inputs_sha256': digest({'state': start_state, 'cameras': cameras0})},
            {'frame': 1, 'cameras': cameras1,
             'inputs_sha256': digest({'state': result_state, 'cameras': cameras1})},
        ]}
        row = [0.0] * 14
        row[6] = row[13] = 1.0
        demo = {
            'sha256': 'a' * 64,
            'total_frames': 2,
            'examples': [{
                'frame': 0, 'result_frame': 1,
                'action_step_interval_inclusive': [0, 0],
                'action_tensor': [row],
                'state': start_state,
                'result_state': result_state,
                'head_image': images['cam_head'],
                'prompt_images': images,
                'result_prompt_images': images,
            }],
            'terminal_observation': {
                'frame': 1, 'state': result_state,
                'head_image': images['cam_head'], 'prompt_images': images,
            },
        }

        def convert(_tensor, _state):
            return [{
                'left_ee_pose': result_state['left_ee_pose'],
                'left_ee_joint_state': [1.0],
                'right_ee_pose': result_state['right_ee_pose'],
                'right_ee_joint_state': [1.0],
            }]

        messages = tool_reference_messages(
            demo, [], convert, report, cameras=CAMERAS,
            image_profile='native_jpeg', image_detail='high',
            image_layout='separate', include_result_observations=False,
        )
        blocks = [json.loads(part['text'])['wrist_camera_geometry']
                  for message in messages for part in message.get('content', [])
                  if part.get('type') == 'input_text'
                  and 'wrist_camera_geometry' in part.get('text', '')]
        self.assertEqual([block['observation_step'] for block in blocks], [0, 1])
        self.assertEqual([block['source'] for block in blocks], ['TRAIN', 'TRAIN'])
        self.assertNotEqual(
            blocks[0]['cameras']['cam_left_wrist']['camera_to_environment'],
            blocks[1]['cameras']['cam_left_wrist']['camera_to_environment'])

    def test_offline_reference_requires_persisted_state_bound_calibrations(self):
        start_state = state()
        result_state = state()
        result_state['left_ee_pose'][0] = 0.01
        cameras = {name: calibration() for name in CAMERAS}

        def binding(robot_state):
            return hashlib.sha256(json.dumps(
                {'state': robot_state, 'cameras': cameras}, sort_keys=True,
                allow_nan=False).encode()).hexdigest()

        episode = {
            'examples': [{
                'frame': 0,
                'state': start_state,
                'result_frame': 1,
                'result_state': result_state,
            }],
            'terminal_observation': {'frame': 1, 'state': result_state},
        }
        rows = [
            {'frame': 0, 'cameras': cameras, 'inputs_sha256': binding(start_state)},
            {'frame': 1, 'cameras': cameras, 'inputs_sha256': binding(result_state)},
        ]
        _offline_wrist_calibration_preflight(
            episode, {'observation_calibrations': rows}, Path('verification.json'))
        with self.assertRaisesRegex(ValueError, r'frames \[1\]'):
            _offline_wrist_calibration_preflight(
                episode, {'observation_calibrations': rows[:1]},
                Path('verification.json'))


class WristDialogueTests(unittest.TestCase):
    def _payload(self):
        with tempfile.TemporaryDirectory(prefix='roboicl-wrist-policy-') as directory:
            path = Path(directory) / 'harness.json'
            harness = {
                'predict_horizon': 1,
                'execute_horizon': 1,
                'feedback_frames': 1,
                'demo_cameras': CAMERAS,
                'feedback_cameras': CAMERAS,
                'image_profile': 'native_jpeg',
                'image_layout': 'triptych',
            }
            path.write_text(json.dumps(harness), encoding='utf-8')
            env = {
                'ASTRA_API_KEY': 'offline',
                'ASTRA_LOG_DIR': directory,
                'ASTRA_DEMO_MANIFEST': '',
                'ASTRA_HARNESS_CONFIG': str(path),
            }
            with patch.dict(os.environ, env, clear=False):
                model = Model({})
                obs = {
                    'instruction': 'offline wrist geometry test',
                    'astra_meta': {'step': 0, 'max_episode_steps': 2},
                    'state': state(),
                    'vision': {name: {'color': np.full((480, 640, 3), 128, dtype=np.uint8)}
                               for name in CAMERAS},
                }
                obs['astra_meta']['wrist_calibration_context'] = context()
                head = calibration()
                obs['astra_meta']['head_calibration_context'] = {
                    'source': 'TEST_RUNTIME',
                    'head_reference': head,
                    'initial_sample': {
                        'step': 0,
                        'state': state(),
                        'head': head,
                    },
                    'camera_source': 'synthetic checked test calibration',
                }
                model.update_obs(obs)
                return model.build_payload()

    def test_default_prompt_contains_geometry_and_fixed_intrinsics_once(self):
        payload = self._payload()
        self.assertEqual(payload['tool_choice'], {'type': 'function', 'name': 'act'})
        rendered = json.dumps(payload['input'])
        self.assertIn('wrist_camera_geometry', rendered)
        self.assertNotIn('camera_geometry"', rendered)
        instructions = payload['instructions']
        self.assertNotIn('Head only', instructions)
        self.assertNotIn('not wrist-camera calibration', instructions)
        self.assertIn('left wrist +[0,0], head +[640,0]', instructions)
        self.assertIn('each wrist T is observation-specific', instructions)
        self.assertIn(
            'Pad spacing maps the previous normalized command', instructions)
        self.assertNotIn('yellow', instructions)
        self.assertEqual(instructions.count('USD camera axes'), 1)
        blocks = []
        for item in payload['input']:
            for part in item.get('content', []) if isinstance(item, dict) else []:
                if part.get('type') != 'input_text':
                    continue
                try:
                    value = json.loads(part['text'])
                except (KeyError, TypeError, json.JSONDecodeError):
                    continue
                blocks.append(value)
        fixed = [value['wrist_camera_intrinsics'] for value in blocks
                 if 'wrist_camera_intrinsics' in value]
        heads = [value['head_camera_calibration'] for value in blocks
                 if 'head_camera_calibration' in value]
        geometry = [value['wrist_camera_geometry'] for value in blocks
                    if 'wrist_camera_geometry' in value]
        self.assertEqual(len(fixed), 1)
        self.assertEqual(len(heads), 1)
        self.assertEqual(len(geometry), 1)
        self.assertEqual(set(fixed[0]['cameras']), set(WRISTS))
        self.assertEqual(heads[0]['camera'], 'cam_head')
        self.assertTrue(all(
            'intrinsic_matrix' not in camera
            for camera in geometry[0]['cameras'].values()))
        self.assertEqual(set(geometry[0]['cameras']), set(WRISTS))
        self.assertIn(
            'own_gripper_guides', geometry[0]['cameras']['cam_left_wrist'])
        self.assertNotIn('cam_head', geometry[0]['cameras'])


if __name__ == '__main__':
    unittest.main()
