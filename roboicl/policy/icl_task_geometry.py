"""Task-scoped, advisory measurements from the current public RGB cameras.

Only the selected task can expose its landmark schema.  No scene object pose,
reward state, or robot action is read or produced here.
"""

import math

from .icl_camera_geometry import _dot, _norm, _ray, _sub, _triangulate


ICL_TASK_FEATURES = {
    'insert_key': ('key_tip', 'key_shoulder', 'slot_center', 'slot_axis_ref'),
    'hang_mugs': ('handle_center', 'handle_left', 'handle_right', 'peg_tip', 'peg_base'),
    'insert_tubes': ('tube_tip', 'tube_shaft', 'hole_center', 'hole_axis_ref'),
    'pack_objects_into_box': ('object_bottom', 'opening_center', 'rim_near',
                              'rim_far', 'rim_left', 'rim_right'),
}

ICL_TASK_PURPOSE = {
    'insert_key': ('Mark the key tip and shoulder plus slot center and a visible '
                   'slot-axis reference. Geometry estimates tip offset and axis tilt; '
                   'the key teeth/front-back orientation still requires RGB judgment.'),
    'hang_mugs': ('Mark the handle opening center and its left/right inner edges '
                  'plus peg tip/base. Geometry estimates threading offset and '
                  'aperture width; keep checking occlusion and cup-body clearance.'),
    'insert_tubes': ('Mark the tube lower tip and a point up its shaft plus the '
                     'empty hole center and a point along its axis. Geometry '
                     'estimates tip offset and tilt, not insertion force.'),
    'pack_objects_into_box': ('Mark the carried object lowest visible point, '
                              'opening center, and four visible rim points. '
                              'Geometry estimates rim clearance only; it cannot '
                              'guarantee object-body or finger collision clearance.'),
}

ICL_MOVING_TARGET = {
    'insert_key': ('key_tip', 'slot_center'),
    'hang_mugs': ('handle_center', 'peg_tip'),
    'insert_tubes': ('tube_tip', 'hole_center'),
    'pack_objects_into_box': ('object_bottom', 'opening_center'),
}


def icl_task_geometry_schema(task):
    """Strict nullable landmark payload for one authorized task."""
    if task not in ICL_TASK_FEATURES:
        raise ValueError('unsupported_icl_task_geometry')
    pixel = {'type': ['array', 'null'], 'items': {'type': 'number'},
             'minItems': 2, 'maxItems': 2}
    pair = {'type': 'object', 'additionalProperties': False,
            'properties': {'head': pixel, 'wrist': pixel},
            'required': ['head', 'wrist']}
    return {'type': ['object', 'null'], 'additionalProperties': False,
            'properties': {
                'second_camera': {'type': 'string', 'enum': ['cam_left_wrist', 'cam_right_wrist']},
                'landmarks': {'type': 'object', 'additionalProperties': False,
                              'properties': {name: pair for name in ICL_TASK_FEATURES[task]},
                              'required': list(ICL_TASK_FEATURES[task])}},
            'required': ['second_camera', 'landmarks']}


def _icl_angle_degrees(a, b):
    length = _norm(a) * _norm(b)
    if length <= 1e-8:
        return None
    cosine = max(-1.0, min(1.0, _dot(a, b) / length))
    # An image landmark gives the axis line, not a reliable directed insertion
    # vector. Treat parallel and antiparallel lines as the same alignment.
    return round(math.degrees(math.acos(abs(cosine))), 2)


def icl_estimate_task_geometry(task, proposal, calibrations):
    """Measure task landmarks softly; never turn an estimate into a command."""
    empty = {'status': 'unavailable', 'confidence': 'low',
             'moving_minus_target_m': None, 'visual_delta_normalized': None}
    try:
        if task not in ICL_TASK_FEATURES or not isinstance(proposal, dict):
            return empty
        second = proposal['second_camera']
        if second not in ('cam_left_wrist', 'cam_right_wrist'):
            return empty
        landmarks = proposal['landmarks']
        if not isinstance(landmarks, dict):
            return empty
        metric, valid_rays = {}, []
        for feature in ICL_TASK_FEATURES[task]:
            pair = landmarks[feature]
            if not isinstance(pair, dict):
                return empty
            views = []
            for suffix, name in (('head', 'cam_head'), ('wrist', second)):
                pixel = pair[suffix]
                if pixel is not None:
                    ray = _ray(calibrations[name], pixel)
                    views.append((name, pixel, ray))
            if len(views) == 2:
                result = _triangulate(views[0][2], views[1][2])
                if result is not None:
                    metric[feature] = result[0]
                    valid_rays.append((result[1], result[2]))
        moving, target = ICL_MOVING_TARGET[task]
        common = next((suffix for suffix in ('head', 'wrist')
                       if landmarks[moving][suffix] is not None and
                          landmarks[target][suffix] is not None), None)
        if common is None:
            return empty
        visual = [round(landmarks[moving][common][i] - landmarks[target][common][i], 5)
                  for i in (0, 1)]
        if moving not in metric or target not in metric:
            return {**empty, 'status': 'visual_only', 'visual_delta_normalized': visual}
        gap = max(x[0] for x in valid_rays) if valid_rays else math.inf
        angle = min(x[1] for x in valid_rays) if valid_rays else 0
        confidence = ('high' if gap <= .02 and angle >= 3 else
                      'medium' if gap <= .06 and angle >= 1 else 'low')
        result = {**empty, 'status': 'measured', 'confidence': confidence,
                  'moving_minus_target_m': [round(x, 5) for x in
                                            _sub(metric[moving], metric[target])],
                  'visual_delta_normalized': visual,
                  'max_ray_gap_m': round(gap, 5),
                  'min_ray_angle_deg': round(angle, 2)}
        if task in ('insert_key', 'insert_tubes'):
            tip, shoulder, center, axis_ref = (
                ('key_tip', 'key_shoulder', 'slot_center', 'slot_axis_ref') if task == 'insert_key'
                else ('tube_tip', 'tube_shaft', 'hole_center', 'hole_axis_ref'))
            result['axis_misalignment_deg'] = (
                _icl_angle_degrees(_sub(metric[tip], metric[shoulder]),
                               _sub(metric[center], metric[axis_ref]))
                if all(name in metric for name in (tip, shoulder, center, axis_ref)) else None)
            if task == 'insert_key':
                result['front_back_resolved'] = False
        elif task == 'hang_mugs':
            result['handle_aperture_width_m'] = (
                round(_norm(_sub(metric['handle_right'], metric['handle_left'])), 5)
                if all(name in metric for name in ('handle_left', 'handle_right')) else None)
            peg_axis = (_sub(metric['peg_tip'], metric['peg_base'])
                        if all(name in metric for name in ('peg_tip', 'peg_base')) else None)
            result['peg_axis_unit'] = ([round(x / _norm(peg_axis), 5) for x in peg_axis]
                                       if peg_axis is not None and _norm(peg_axis) > 1e-8 else None)
        elif task == 'pack_objects_into_box':
            rims = ('rim_near', 'rim_far', 'rim_left', 'rim_right')
            result['vertical_rim_clearance_m'] = (
                round(metric['object_bottom'][2] - max(metric[name][2] for name in rims), 5)
                if all(name in metric for name in rims) else None)
            result['opening_width_m'] = (
                round(_norm(_sub(metric['rim_right'], metric['rim_left'])), 5)
                if all(name in metric for name in ('rim_left', 'rim_right')) else None)
            result['collision_free_established'] = False
        return result
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, OverflowError):
        return empty
