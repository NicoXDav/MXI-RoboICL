"""Optional pour-only measurement from public, same-observation camera calibration.

No scene object pose is read. A poor or missing correspondence never rejects an act.
"""
import math


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(v):
    return math.sqrt(_dot(v, v))


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _ray(calibration, pixel):
    if len(pixel) != 2 or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or v > 1 for v in pixel):
        raise ValueError('invalid_normalized_pixel')
    k = calibration['intrinsic_matrix']
    t = calibration['camera_to_environment']
    h, w = calibration['shape'][:2]
    if w <= 0 or h <= 0 or k[0][0] <= 0 or k[1][1] <= 0:
        raise ValueError('invalid_calibration')
    u, v = pixel[0] * w, pixel[1] * h
    local = [(u - k[0][2]) / k[0][0], -(v - k[1][2]) / k[1][1], -1.0]
    direction = [sum(t[i][j] * local[j] for j in range(3)) for i in range(3)]
    length = _norm(direction)
    if length <= 0:
        raise ValueError('invalid_camera_ray')
    return [t[i][3] for i in range(3)], [x / length for x in direction]


def _triangulate(a, b):
    p1, d1 = a
    p2, d2 = b
    cosine = _dot(d1, d2)
    determinant = max(0.0, 1.0 - cosine * cosine)
    angle = math.degrees(math.acos(min(1.0, abs(cosine))))
    if determinant < 1e-6:
        return None
    between = _sub(p2, p1)
    rhs1, rhs2 = _dot(d1, between), -_dot(d2, between)
    s = (rhs1 + cosine * rhs2) / determinant
    t = (cosine * rhs1 + rhs2) / determinant
    if min(s, t) <= 0:
        return None
    q1 = [p1[i] + s * d1[i] for i in range(3)]
    q2 = [p2[i] + t * d2[i] for i in range(3)]
    return [(q1[i] + q2[i]) / 2 for i in range(3)], _norm(_sub(q1, q2)), angle


def estimate_alignment(points, calibrations):
    """Return a soft metric measurement or visual-only fallback, never an action."""
    empty = {'status': 'unavailable', 'confidence': 'low', 'offset_m': None,
             'visual_delta_normalized': None}
    try:
        if not isinstance(points, dict) or any(name not in points for name in ('lip', 'mouth')):
            return empty
        lip, mouth = points['lip'], points['mouth']
        common = [name for name in lip if name in mouth and name in calibrations]
        if not common:
            return empty
        first = common[0]
        visual = [float(lip[first][i] - mouth[first][i]) for i in range(2)]
        rays = {feature: [] for feature in ('lip', 'mouth')}
        for name in common[:2]:
            for feature in rays:
                rays[feature].append(_ray(calibrations[name], points[feature][name]))
        fallback = {'status': 'visual_only', 'confidence': 'low', 'offset_m': None,
                    'visual_delta_normalized': visual}
        if len(common) < 2:
            return fallback
        lip3 = _triangulate(*rays['lip'])
        mouth3 = _triangulate(*rays['mouth'])
        if lip3 is None or mouth3 is None:
            return fallback
        gap = max(lip3[1], mouth3[1])
        angle = min(lip3[2], mouth3[2])
        confidence = 'high' if gap <= .02 and angle >= 3 else 'medium' if gap <= .06 and angle >= 1 else 'low'
        return {'status': 'measured', 'confidence': confidence,
                'offset_m': [round(x, 5) for x in _sub(lip3[0], mouth3[0])],
                'visual_delta_normalized': visual, 'ray_gap_m': round(gap, 5),
                'min_ray_angle_deg': round(angle, 2)}
    except (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, OverflowError):
        return empty
