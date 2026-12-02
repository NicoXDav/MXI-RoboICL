"""Read-only two-view triangulation of one explicitly model-selected feature."""
import json
import numpy as np

from .camera_geometry import project

LOCALIZATION_INSTRUCTIONS = (
    'Default to the original act tool. Only if a 3D feature position helps the current '
    'approach/alignment AND you clearly see the SAME physical feature in two calibrated '
    'views of the latest LIVE observation, you may instead reply with plain JSON '
    '(no tool call or markdown): {"type":"localization_request",'
    '"observation_id":"copy-current-id","target":"visible object tip",'
    '"pixels":{"cam_head":[220,237],"cam_left_wrist":[402,410]}}. '
    'Use actual current values and exactly two different cameras from current view_specs. '
    'Coordinates [u,v] are tile-local pixels in the displayed current camera RGB, '
    'before layout_offset_uv; subtract that offset if reading a triptych. '
    'Do not select gripper marks, occluded guesses, old/packed history images, or TRAIN. '
    'Prefer unambiguous tips or distinct corners belonging to the intended object. '
    'At most ONE localization attempt is permitted per observation, with zero robot steps. '
    'After its result or rejection, call original act using the SAME observation. '
    'A geometrically accepted point is not verified object identity, a grasp pose, surface '
    'normal, contact, or collision-free path. If matching or calibration is unavailable, '
    'use normal RGB/ICL control; do not retry or force an observation motion.'
)


def strict_json(text, max_length=8192):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('Duplicate JSON key')
            value[key] = item
        return value
    def invalid(value):
        raise ValueError('Nonfinite JSON number')
    if not isinstance(text, str) or len(text) > max_length:
        raise ValueError('Invalid or oversized JSON message')
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def text_request(outputs):
    messages = [item for item in outputs if item.get('type') == 'message']
    if (len(messages) != 1 or messages[0].get('role') != 'assistant'
            or any(item.get('type') == 'function_call' for item in outputs)):
        raise ValueError('Expected exactly one plain assistant JSON message, no action')
    parts = messages[0].get('content', [])
    if (not isinstance(parts, list) or not parts
            or any(not isinstance(p, dict) or p.get('type') != 'output_text'
                   or not isinstance(p.get('text'), str) for p in parts)):
        raise ValueError('Expected plain output_text JSON')
    return strict_json(''.join(p['text'] for p in parts))


def triangulate(request, views):
    if (not isinstance(request, dict)
            or set(request) != {'type', 'observation_id', 'target', 'pixels'}
            or request['type'] != 'localization_request'
            or not isinstance(request['target'], str) or not request['target'].strip()
            or len(request['target']) > 200):
        raise ValueError('Invalid localization request fields')
    pixels = request['pixels']
    if not isinstance(pixels, dict) or len(pixels) != 2 or not set(pixels).issubset(views):
        raise ValueError('Exactly two current calibrated camera tiles required')
    calibrated = []
    for name, uv in pixels.items():
        view = views[name]
        if (not isinstance(uv, list) or len(uv) != 2
                or any(type(v) not in (int, float) or not np.isfinite(v) for v in uv)):
            raise ValueError('Finite pixel pair required')
        width, height = view['size_wh']
        if not 0 <= uv[0] < width or not 0 <= uv[1] < height:
            raise ValueError('Pixel out of bounds')
        calibrated.append((name, view, np.asarray(uv, float)))
    point, angle, gap = _intersect(calibrated, [row[2] for row in calibrated])
    residuals = {}
    for name, view, uv in calibrated:
        projected = project(point, view)
        if not projected['in_image']:
            raise ValueError('Reconstructed point outside current view')
        residuals[name] = float(np.linalg.norm(np.asarray(projected['uv']) - uv))
    if max(residuals.values()) > 2.:
        raise ValueError('reprojection_error_exceeds_2px')
    if gap > .02:
        raise ValueError('ray_separation_exceeds_0.02m')
    sensitivity = 0.
    for i in range(2):
        for axis in range(2):
            for sign in (-1., 1.):
                changed = [row[2].copy() for row in calibrated]
                changed[i][axis] += sign
                other, _, _ = _intersect(calibrated, changed)
                sensitivity = max(sensitivity, float(np.linalg.norm(other - point)))
    if not np.isfinite(sensitivity) or sensitivity > .02:
        raise ValueError('unstable_under_1px_perturbation_exceeds_0.02m')
    return {'status': 'ok', 'observation_id': request['observation_id'], 'target': request['target'],
            'point_environment_m': point.tolist(), 'ray_angle_deg': angle,
            'ray_separation_m': gap, 'reprojection_error_px': residuals,
            'pixel_sensitivity_max_displacement_m': sensitivity,
            'conditioning_interpretation': 'coordinatewise sensitivity heuristic, not a confidence interval',
            'semantic_identity_verified': False, 'executed_steps': 0}


def _intersect(calibrated, pixels):
    rays = []
    for (_, view, _), uv in zip(calibrated, pixels):
        k = np.asarray(view['intrinsic_matrix'])
        transform = np.asarray(view['camera_to_environment'])
        ray = transform[:3, :3] @ (np.linalg.solve(k, [*uv, 1.]) * [1., -1., -1.])
        ray /= np.linalg.norm(ray)
        rays.append((transform[:3, 3], ray))
    (p0, d0), (p1, d1) = rays
    angle = float(np.degrees(np.arccos(np.clip(abs(d0 @ d1), 0., 1.))))
    if angle < 1.:
        raise ValueError('insufficient_ray_angle')
    matrix = np.column_stack((d0, -d1))
    if np.linalg.cond(matrix) > 1e6:
        raise ValueError('ill_conditioned_rays')
    depths = np.linalg.lstsq(matrix, p1 - p0, rcond=None)[0]
    if np.min(depths) <= 1e-8:
        raise ValueError('point_behind_camera')
    a, b = p0 + depths[0]*d0, p1 + depths[1]*d1
    point = (a+b)/2.
    if not np.isfinite(point).all():
        raise ValueError('nonfinite_intersection')
    return point, angle, float(np.linalg.norm(a-b))
