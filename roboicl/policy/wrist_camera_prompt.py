"""Observation-aligned wrist geometry and deterministic gripper guides."""
from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageDraw

from .head_calibration_capture import WRIST_CAMERAS, camera_arrays


# Public ARX X5 link6/gripper geometry, in the commanded link6 frame (meters).
# The grasp center is deliberately called nominal: RoboDojo reports link6, not
# a measured contact point or an object-relative grasp pose.
GRASP_CENTER_LINK6 = np.array([0.150, 0.0, 0.0], dtype=np.float64)
PAD_EDGE_X = (0.14257, 0.15757)
PAD_EDGE_Z = -0.00024363
PAD_INNER_OFFSET = 0.000404
# RoboDojo maps the normalized command through ``gripper_scale`` before it
# reaches the two X5 prismatic finger joints.  The negative closed target is
# intentional preload, but the public URDF joint cannot move below zero.
GRIPPER_CONTROL_MIN_M = -0.010
GRIPPER_CONTROL_MAX_M = 0.044
GRIPPER_URDF_MIN_M = 0.0
GRIPPER_URDF_MAX_M = 0.044
ARM_CAMERA = {'left': 'cam_left_wrist', 'right': 'cam_right_wrist'}


def wrist_calibration_conventions(shared_camera_conventions=False):
    """A compact contract; per-frame blocks carry the numerical values."""
    camera_contract = (
        'Its K/T, axes, environment frame, projection, and pixel convention follow the shared '
        'calibrated-camera convention above. '
        if shared_camera_conventions else
        'K and uv use continuous top-left coordinates in that camera tile before any layout '
        'offset. camera_to_environment maps USD camera axes (+X right,+Y up,-Z forward) into '
        'the same environment frame as EE poses. '
    )
    return {'type': 'input_text', 'text': (
        'Wrist geometry is observation-specific: every wrist_camera_geometry block belongs only '
        'to its source and observation_step; TEST_RUNTIME means the active LIVE episode. '
        + camera_contract + 'Deterministic projection has already been done: the red '
        'cross in each wrist RGB is the nominal grasp center of that camera\'s arm, and the cyan '
        'segments are its nominal inner finger-pad edges. Use these guides directly for visual '
        'servoing; do not spend reasoning on re-deriving their pixels. Fixed wrist K is supplied '
        'once in wrist_camera_intrinsics; each observation block references it and supplies '
        'dynamic T. Pad spacing maps the previous normalized command through RoboDojo\'s X5 '
        'gripper scale and clips it to the public URDF joint limits; it is not a measured aperture, '
        'contact, object depth, or grasp-success signal. K/T alone does not '
        'supply object correspondences or depth; do not invent triangulation without matching pixels.'
    )}


def _image(url):
    if not isinstance(url, str) or not url.startswith('data:image/jpeg;base64,'):
        raise ValueError('Wrist geometry requires JPEG data URLs')
    try:
        raw = base64.b64decode(url.split(',', 1)[1], validate=True)
        with Image.open(BytesIO(raw)) as picture:
            if picture.format != 'JPEG':
                raise ValueError('Wrist geometry requires JPEG images')
            picture.load()
            return picture.convert('RGB')
    except (OSError, ValueError) as exc:
        raise ValueError(f'Invalid wrist camera image: {exc}') from exc


def _effective_camera(camera, image_url, image_profile, image_layout):
    k, transform, shape = camera_arrays(camera)
    width, height = int(shape[1]), int(shape[0])
    with _image(image_url) as picture:
        size = picture.size
    if image_profile == 'thumbnail_jpeg':
        with Image.new('RGB', (width, height)) as expected:
            expected.thumbnail((384, 384))
            expected_size = expected.size
    elif image_profile == 'native_jpeg':
        expected_size = (width, height)
    else:
        raise ValueError('Unknown camera image profile')
    if size != expected_size:
        raise ValueError('Wrist calibration/image size mismatch')
    if image_layout == 'triptych' and (image_profile != 'native_jpeg' or size != (640, 480)):
        raise ValueError('Triptych wrist calibration requires native 640x480 tiles')
    if image_layout not in ('separate', 'triptych'):
        raise ValueError('Unknown camera image layout')
    scale = np.diag([size[0] / width, size[1] / height, 1.0])
    return scale @ k, transform, size


def _rotation_wxyz(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError('Invalid EE quaternion for wrist guides')
    norm = np.linalg.norm(q)
    if abs(norm - 1.0) > 0.01:
        raise ValueError('EE quaternion for wrist guides is not unit length')
    w, x, y, z = q / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)


def _link6_to_environment(point, ee_pose):
    pose = np.asarray(ee_pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Wrist guides require a finite 7D EE pose')
    return pose[:3] + _rotation_wxyz(pose[3:]) @ np.asarray(point, dtype=np.float64)


def _project(point, k, camera_to_environment, size):
    transform = np.asarray(camera_to_environment, dtype=np.float64)
    usd = transform[:3, :3].T @ (np.asarray(point) - transform[:3, 3])
    cv = np.array([usd[0], -usd[1], -usd[2]], dtype=np.float64)
    if cv[2] <= 1e-8:
        return {'uv': None, 'depth_m': float(cv[2]), 'in_image': False}
    homogeneous = k @ cv
    uv = homogeneous[:2] / homogeneous[2]
    return {
        'uv': [float(uv[0]), float(uv[1])],
        'depth_m': float(cv[2]),
        'in_image': bool(0 <= uv[0] < size[0] and 0 <= uv[1] < size[1]),
    }


def _pad_edges(pose, joint_positions, k, transform, size):
    edges = []
    for sign, joint_position in zip((1.0, -1.0), joint_positions):
        y = sign * (PAD_INNER_OFFSET + joint_position)
        edge_environment = [
            _link6_to_environment([x, y, PAD_EDGE_Z], pose)
            for x in PAD_EDGE_X
        ]
        edges.append({
            'environment_xyz': [point.tolist() for point in edge_environment],
            'projection': [_project(point, k, transform, size) for point in edge_environment],
        })
    return edges


def _landmarks(state, arm, k, transform, size):
    pose = state.get(f'{arm}_ee_pose')
    gripper = state.get(f'{arm}_ee_joint_state')
    if not isinstance(gripper, (list, tuple)) or len(gripper) != 1:
        raise ValueError('Wrist guides require one normalized gripper command')
    command = float(gripper[0])
    if not np.isfinite(command) or not 0 <= command <= 1:
        raise ValueError('Invalid normalized gripper command for wrist guides')
    center_environment = _link6_to_environment(GRASP_CENTER_LINK6, pose)
    controller_target = (GRIPPER_CONTROL_MIN_M
                         + (GRIPPER_CONTROL_MAX_M - GRIPPER_CONTROL_MIN_M) * command)
    command_joint_position = float(np.clip(
        controller_target, GRIPPER_URDF_MIN_M, GRIPPER_URDF_MAX_M))
    command_joint_positions = [command_joint_position, command_joint_position]
    return {
        'arm': arm,
        'ee_pose_semantics': 'link6; nominal grasp center is offset from it',
        'nominal_grasp_center_environment_xyz_m': center_environment.tolist(),
        'nominal_grasp_center_projection': _project(center_environment, k, transform, size),
        'nominal_inner_pad_edges': _pad_edges(
            pose, command_joint_positions, k, transform, size),
        'nominal_gripper_command': command,
        'nominal_urdf_joint_position_each_side_m': command_joint_position,
        'nominal_inner_pad_separation_m': (
            2 * PAD_INNER_OFFSET + sum(command_joint_positions)),
        'controller_target_clipped_to_urdf': not np.isclose(
            controller_target, command_joint_position, atol=1e-12, rtol=0),
        'guide_position_source': 'previous_command_mapped_and_urdf_clipped',
        'opening_measurement': False,
    }


def _round(value):
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, dict):
        return {key: _round(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round(item) for item in value]
    return value


def _draw_guides(image_url, landmarks, image_profile):
    picture = _image(image_url)
    draw = ImageDraw.Draw(picture)
    scale = picture.width / 640.0
    width = max(2, int(round(3 * scale)))
    radius = max(4, int(round(7 * scale)))
    cyan = (0, 255, 255)
    red = (255, 48, 48)
    for edge in landmarks['nominal_inner_pad_edges']:
        projected = [point['uv'] for point in edge['projection']]
        if all(point is not None for point in projected):
            draw.line([tuple(point) for point in projected], fill=cyan, width=width)
    center = landmarks['nominal_grasp_center_projection']['uv']
    if center is not None:
        x, y = center
        draw.line([(x-radius, y), (x+radius, y)], fill=red, width=width)
        draw.line([(x, y-radius), (x, y+radius)], fill=red, width=width)
    stream = BytesIO()
    quality = 80 if image_profile == 'thumbnail_jpeg' else 90
    picture.save(stream, format='JPEG', quality=quality, subsampling=0)
    return 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def _prompt_guides(landmarks):
    """Keep model-facing geometry compact; detailed 3D pad points stay local."""
    center = landmarks['nominal_grasp_center_projection']
    guides = {
        'ee_pose_semantics': landmarks['ee_pose_semantics'],
        'nominal_grasp_center_environment_xyz_m':
            landmarks['nominal_grasp_center_environment_xyz_m'],
        'nominal_grasp_center_uv': center['uv'],
        'nominal_grasp_center_in_image': center['in_image'],
        'nominal_inner_pad_edges_uv': [
            [point['uv'] for point in edge['projection']]
            for edge in landmarks['nominal_inner_pad_edges']
        ],
        'nominal_gripper_command': landmarks['nominal_gripper_command'],
        'nominal_urdf_joint_position_each_side_m':
            landmarks['nominal_urdf_joint_position_each_side_m'],
        'nominal_inner_pad_separation_m':
            landmarks['nominal_inner_pad_separation_m'],
        'controller_target_clipped_to_urdf':
            landmarks['controller_target_clipped_to_urdf'],
        'guide_position_source': landmarks['guide_position_source'],
        'opening_measurement': landmarks['opening_measurement'],
    }
    return guides


def wrist_intrinsics_content(camera_sets, images, *, image_profile='thumbnail_jpeg',
                             image_layout='separate'):
    """Return one fixed K block after checking every TRAIN/LIVE calibration."""
    if not isinstance(camera_sets, (list, tuple)) or not camera_sets:
        raise ValueError('Fixed wrist intrinsics require at least one calibration set')
    values = {}
    for name in WRIST_CAMERAS:
        if name not in images:
            raise ValueError(f'Fixed wrist intrinsics are missing the matching image: {name}')
        first = camera_sets[0]
        if not isinstance(first, dict) or name not in first:
            raise ValueError(f'Fixed wrist intrinsics are missing camera: {name}')
        expected_k, _, expected_size = _effective_camera(
            first[name], images[name], image_profile, image_layout)
        _, _, first_shape = camera_arrays(first[name])
        for cameras in camera_sets[1:]:
            if not isinstance(cameras, dict) or name not in cameras:
                raise ValueError(f'Fixed wrist intrinsics are missing camera: {name}')
            k, _, shape = camera_arrays(cameras[name])
            if not np.array_equal(shape, first_shape):
                raise ValueError(f'Wrist camera image shape changes across observations: {name}')
            scale = np.diag([
                expected_size[0] / int(shape[1]),
                expected_size[1] / int(shape[0]),
                1.0,
            ])
            if not np.allclose(scale @ k, expected_k, atol=1e-8, rtol=0):
                raise ValueError(f'Wrist camera intrinsics change across TRAIN/LIVE: {name}')
        values[name] = {
            'intrinsic_matrix': expected_k.tolist(),
            'image_size_wh': list(expected_size),
            'pixel_coordinates': 'camera tile before layout offset',
        }
    value = _round({
        'fixed_across_train_and_live': True,
        'applies_to_sources': ['TRAIN', 'TEST_RUNTIME'],
        'cameras': values,
    })
    reference = 'wrist_intrinsics_' + _digest(value)[:16]
    value['id'] = reference
    content = {'type': 'input_text', 'text': json.dumps(
        {'wrist_camera_intrinsics': value}, ensure_ascii=False, allow_nan=False,
        separators=(',', ':'))}
    return content, reference


def prepare_wrist_geometry(cameras, state, images, source, step, *,
                           image_profile='thumbnail_jpeg', image_layout='separate',
                           intrinsics_reference=None):
    """Return one prompt block and wrist images carrying identical guides."""
    if source not in ('TRAIN', 'TEST_RUNTIME'):
        raise ValueError('Wrist calibration requires an explicit TRAIN or TEST_RUNTIME source')
    if set(cameras) != set(WRIST_CAMERAS):
        raise ValueError('Wrist calibration requires both calibrated wrist cameras')
    marked = dict(images)
    values = {}
    for arm, name in ARM_CAMERA.items():
        if name not in images:
            raise ValueError(f'Wrist calibration is missing its matching image: {name}')
        k, transform, size = _effective_camera(
            cameras[name], images[name], image_profile, image_layout)
        landmarks = _landmarks(state, arm, k, transform, size)
        marked[name] = _draw_guides(images[name], landmarks, image_profile)
        values[name] = {
            'camera_to_environment': transform.tolist(),
            'pixel_coordinates': 'camera tile before layout offset',
            'image_size_wh': list(size),
            'own_gripper_guides': _prompt_guides(landmarks),
        }
        if intrinsics_reference is None:
            values[name]['intrinsic_matrix'] = k.tolist()
    value = _round({
        'source': source,
        'observation_step': int(step),
        'dynamic_extrinsics': True,
        'cameras': values,
        'guide_overlay': {
            'red_cross': 'nominal grasp center',
            'cyan_segments': 'nominal inner finger-pad edges',
            'train_live_rendering_rule': 'identical',
        },
    })
    if intrinsics_reference is not None:
        if not isinstance(intrinsics_reference, str) or not intrinsics_reference:
            raise ValueError('Wrist intrinsics reference must be a nonempty string')
        value['intrinsics_reference'] = intrinsics_reference
    content = {'type': 'input_text', 'text': json.dumps(
        {'wrist_camera_geometry': value}, ensure_ascii=False, allow_nan=False,
        separators=(',', ':'))}
    return content, marked


def _digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def train_wrist_cameras(report, step, state):
    """Resolve a source-checked per-frame TRAIN calibration from its audit."""
    rows = report.get('observation_calibrations', []) if report else []
    matches = [row for row in rows if row.get('frame') == step]
    if len(matches) != 1:
        raise ValueError(f'TRAIN wrist calibration is unavailable for frame {step}')
    row = matches[0]
    cameras = row.get('cameras')
    if (not isinstance(cameras, dict)
            or not set(WRIST_CAMERAS).issubset(cameras)):
        raise ValueError(f'TRAIN wrist calibration is incomplete for frame {step}')
    if row.get('inputs_sha256') != _digest({'state': state, 'cameras': cameras}):
        raise ValueError(f'TRAIN wrist calibration/state binding failed for frame {step}')
    for name in WRIST_CAMERAS:
        camera_arrays(cameras[name])
    return {name: cameras[name] for name in WRIST_CAMERAS}


def live_wrist_cameras(context, step, state):
    """Validate that runtime K/T and RGB/state share the same observation."""
    if (not isinstance(context, dict)
            or context.get('schema') != 'robodojo.live_wrist_calibration.v1'
            or context.get('source') != 'TEST_RUNTIME'
            or context.get('reference_step') != step):
        raise ValueError('LIVE wrist calibration is missing or belongs to another observation')
    sample = context.get('sample', {})
    cameras = context.get('cameras')
    if (sample.get('step') != step or sample.get('state') != state
            or sample.get('cameras') != cameras):
        raise ValueError('LIVE wrist calibration/state binding failed')
    if not isinstance(cameras, dict) or set(cameras) != set(WRIST_CAMERAS):
        raise ValueError('LIVE wrist calibration requires both wrist cameras')
    for camera in cameras.values():
        camera_arrays(camera)
    return cameras
