"""RGB camera geometry shared by optional Head display and model-selected points.

Only camera calibration and whitelisted proprioception enter this module. No
object states, depth images, detectors, or wrist image overlays are used.
"""
import base64
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from .astra_policy import CAMERAS, STATE_KEYS, plain
from .head_calibration_capture import array, camera_arrays
from .head_camera_prompt import image_size
from .observation_images import TRIPTYCH_CAMERA_ORDER

NOMINAL_GRASP_CENTER_LINK6_M = np.array([.150, 0., 0.])


def capture_camera_calibration(env, obs, step):
    """Use the same renderer-compatible calibration as the core policy."""
    from .head_calibration_capture import capture_camera_calibrations
    cameras = capture_camera_calibrations(env, obs, CAMERAS)
    return {'source': 'TEST_RUNTIME', 'observation_step': int(step),
            'robot_state': {key: plain(obs['state'][key]) for key in STATE_KEYS},
            'cameras': cameras}


def prepare_views(context, state, images, *, step, image_profile, image_layout):
    """Bind effective K/T to exactly the current state and full camera tiles."""
    if (not isinstance(context, dict) or context.get('source') not in ('TEST_RUNTIME', 'TRAIN')
            or context.get('observation_step') != step or context.get('robot_state') != state):
        raise ValueError('Camera calibration does not match source observation/state')
    views = {}
    for name, url in images.items():
        if name not in CAMERAS:
            raise ValueError('Unknown RGB camera')
        camera = context['cameras'][name]
        k, transform, shape = camera_arrays(camera)
        source_size = (int(shape[1]), int(shape[0]))
        if image_profile == 'thumbnail_jpeg':
            with Image.new('RGB', source_size) as expected:
                expected.thumbnail((384, 384)); expected_size = expected.size
        elif image_profile == 'native_jpeg':
            expected_size = source_size
        else:
            raise ValueError('Unknown camera image profile')
        size = image_size(url)
        if size != expected_size:
            raise ValueError('Calibration/image size mismatch')
        if image_layout == 'triptych':
            if image_profile != 'native_jpeg' or size != (640, 480):
                raise ValueError('Triptych geometry requires native 640x480 camera tiles')
            offset = [TRIPTYCH_CAMERA_ORDER.index(name) * 640, 0]
        elif image_layout == 'separate':
            offset = [0, 0]
        else:
            raise ValueError('Unknown camera image layout')
        scale = np.diag([size[0] / source_size[0], size[1] / source_size[1], 1.])
        views[name] = {'size_wh': list(size), 'layout_offset_uv': offset,
                       'intrinsic_matrix': (scale @ k).tolist(),
                       'camera_to_environment': transform.tolist()}
    return views


def nominal_grasp_center(state, arm):
    pose = array(state[f'{arm}_ee_pose'])
    if pose.shape != (7,) or abs(np.linalg.norm(pose[3:]) - 1) > .01:
        raise ValueError('Invalid EE pose for nominal grasp centre')
    rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
    return pose[:3] + rotation.apply(NOMINAL_GRASP_CENTER_LINK6_M)


def project(point, view):
    transform = np.asarray(view['camera_to_environment'], float)
    usd = transform[:3, :3].T @ (np.asarray(point) - transform[:3, 3])
    cv = usd * [1., -1., -1.]
    if cv[2] <= 1e-8:
        return {'uv': None, 'in_image': False}
    value = np.asarray(view['intrinsic_matrix']) @ cv
    uv = value[:2] / value[2]
    width, height = view['size_wh']
    return {'uv': uv.tolist(), 'in_image': bool(0 <= uv[0] < width and 0 <= uv[1] < height)}


def head_projection(images, views, state, source, step):
    """Draw on an immutable RGB copy; a projected mark does not prove visibility."""
    view = views['cam_head']
    arms = {arm: project(nominal_grasp_center(state, arm), view) for arm in ('left', 'right')}
    marked = dict(images)
    if any(item['in_image'] for item in arms.values()):
        with Image.open(BytesIO(base64.b64decode(images['cam_head'].split(',', 1)[1]))) as raw:
            picture = raw.convert('RGB')
        draw = ImageDraw.Draw(picture)
        for arm, color in [('left', (255, 0, 255)), ('right', (255, 230, 0))]:
            if arms[arm]['in_image']:
                x, y = arms[arm]['uv']
                draw.line((x-5, y, x+5, y), fill=color, width=2)
                draw.line((x, y-5, x, y+5), fill=color, width=2)
                draw.text((x+7, y-5), 'L' if arm == 'left' else 'R', fill=color)
        stream = BytesIO(); picture.save(stream, format='JPEG', quality=90)
        marked['cam_head'] = 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')
    return {'source': source, 'observation_step': step, 'status': 'ok', 'arms': arms,
            'contact_or_visibility_verified': False,
            'nominal_center_link6_m': NOMINAL_GRASP_CENTER_LINK6_M.tolist()}, marked
