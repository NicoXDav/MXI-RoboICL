"""SE(3) boundary conversions for world metres and scalar-first quaternions.

SciPy supplies quaternion/matrix conversions. The short-angle interpolation
branch preserves the evaluated route's rotation timing and endpoints.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if np.dot(q, q) < np.finfo(float).eps:
        return Rotation.identity()
    return Rotation.from_quat(q, scalar_first=True)


def pose_to_matrix(pose):
    p = np.asarray(pose, dtype=float)
    return np.block([[_rotation(p[3:7]).as_matrix(), p[:3, None]],
                     [np.zeros((1, 3)), np.ones((1, 1))]])


def matrix_to_pose(matrix):
    t = np.asarray(matrix, dtype=float)
    q = Rotation.from_matrix(t[:3, :3]).as_quat(canonical=True, scalar_first=True)
    return np.concatenate((t[:3, 3], q)).tolist()


def rotation_from_rpy_deg(roll, pitch, yaw):
    return Rotation.from_euler('xyz', [roll, pitch, yaw], degrees=True).as_matrix()


def rpy_deg(rotation):
    # Preserve the extrinsic-XYZ convention, including its singular branch.
    r = np.asarray(rotation)
    c = np.hypot(r[0, 0], r[1, 0])
    if c > np.finfo(float).eps * 4:
        angles = (np.arctan2(r[2, 1], r[2, 2]), np.arctan2(-r[2, 0], c), np.arctan2(r[1, 0], r[0, 0]))
    else:
        angles = (np.arctan2(-r[1, 2], r[1, 1]), np.arctan2(-r[2, 0], c), 0.)
    return np.degrees(angles).tolist()


def angle_between_deg(rotation_a, rotation_b):
    inner = np.einsum('ij,ij->', rotation_a, rotation_b)
    return float(np.rad2deg(np.arccos(np.clip((inner - 1.) / 2., -1., 1.))))


def slerp(rotation_a, rotation_b, fraction):
    pair = Rotation.from_matrix(np.stack((rotation_a, rotation_b))).as_quat(scalar_first=True)
    cosine = float(np.dot(pair[0], pair[1]))
    pair[1] *= 1 if cosine >= 0 else -1
    cosine = min(1., abs(cosine))
    weights = np.array([1. - fraction, fraction])
    if cosine <= .9995:
        arc = np.arccos(cosine)
        weights = np.sin(weights * arc) / np.sin(arc)
    return _rotation(weights @ pair).as_matrix()
