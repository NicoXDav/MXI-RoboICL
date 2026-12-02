"""Capture renderer-compatible live camera K/T without scene-truth access."""
import numpy as np
from scipy.spatial.transform import Rotation
from .astra_policy import STATE_KEYS, plain


WRIST_CAMERAS = ('cam_left_wrist', 'cam_right_wrist')


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite camera calibration')
    return result


def camera_arrays(camera):
    k, transform, shape = (array(camera[key]) for key in
        ('intrinsic_matrix', 'camera_to_environment', 'shape'))
    if k.shape != (3, 3) or transform.shape != (4, 4) or shape.shape != (3,):
        raise ValueError('Invalid camera calibration shape')
    if (min(k[0, 0], k[1, 1]) <= 1 or not np.allclose(k[2], [0, 0, 1], atol=1e-9, rtol=0)
            or k[1, 0] != 0 or min(shape[:2]) <= 0 or shape[2] != 3
            or not np.equal(shape, shape.astype(int)).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            or abs(np.linalg.det(transform[:3, :3]) - 1) > 1e-5):
        raise ValueError('Invalid camera intrinsics, pose, or image shape')
    return k, transform, shape


def _camera_calibration(env, obs, name):
    """Read one camera pose and the K used by RoboDojo's renderer contract.

    ``Camera.get_intrinsics_matrix`` is deliberately not used here.  In the
    current Isaac Core Camera implementation it derives head-camera ``fy``
    from an aperture/aspect convention that does not match the rendered RGB.
    RoboDojo's manager helper is the same square-pixel config contract used by
    the dataset writer and agrees with RGB reprojection for all three cameras.
    """
    camera_manager = env.camera_manager
    try:
        camera_id = camera_manager.camera_names[0].index(name)
    except (AttributeError, IndexError, ValueError) as exc:
        raise ValueError(f'Live camera is unavailable: {name}') from exc
    camera = camera_manager.cameras[0][camera_id]
    position, quaternion = camera.get_world_pose(camera_axes='usd')
    p, q = array(position), array(quaternion)
    if p.shape != (3,) or q.shape != (4,) or abs(np.linalg.norm(q) - 1) > .001:
        raise ValueError(f'Invalid live camera world pose: {name}')
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    origin = array(env.robot_manager.scene.env_origins[0])
    if origin.shape != (3,):
        raise ValueError('Invalid environment origin')
    transform[:3, 3] = p - origin
    if not hasattr(camera_manager, 'get_camera_intrinsics'):
        raise ValueError('RoboDojo renderer-compatible camera intrinsics helper is unavailable')
    k = array(camera_manager.get_camera_intrinsics(camera_id, env_id=0))
    shape = list(obs['vision'][name]['color'].shape)
    if list(camera.get_resolution()) != [shape[1], shape[0]]:
        raise ValueError(f'Live RGB resolution differs from camera calibration: {name}')
    result = {
        'intrinsic_matrix': k.tolist(),
        'camera_to_environment': transform.tolist(),
        'shape': shape,
    }
    camera_arrays(result)
    return result


def capture_camera_calibrations(env, obs, cameras):
    if env.num_envs != 1:
        raise ValueError('Camera calibration requires one live environment')
    names = tuple(cameras)
    if not names or len(set(names)) != len(names):
        raise ValueError('Camera calibration requires unique camera names')
    return {name: _camera_calibration(env, obs, name) for name in names}


def _sample(obs, step, cameras):
    state = {key: plain(obs['state'][key]) for key in STATE_KEYS}
    return {'step': int(step), 'state': state, 'cameras': cameras}


def capture_head_calibration(env, obs):
    head = capture_camera_calibrations(env, obs, ('cam_head',))['cam_head']
    sample = _sample(obs, 0, {'cam_head': head})
    return {'source': 'TEST_RUNTIME', 'head_reference': head,
            'initial_sample': {'step': 0, 'state': sample['state'], 'head': head},
            'camera_source': 'RoboDojo renderer-config K; live Camera.get_world_pose(camera_axes=usd); environment origin subtracted'}


def capture_wrist_calibration(env, obs, step):
    cameras = capture_camera_calibrations(env, obs, WRIST_CAMERAS)
    return {
        'schema': 'robodojo.live_wrist_calibration.v1',
        'source': 'TEST_RUNTIME',
        'reference_step': int(step),
        'cameras': cameras,
        'sample': _sample(obs, step, cameras),
        'camera_source': (
            'RoboDojo renderer-config K; live Camera.get_world_pose(camera_axes=usd); '
            'environment origin subtracted'
        ),
    }
