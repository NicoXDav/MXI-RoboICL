"""Cartesian waypoint IK and a task-local scalar joint-path clock.

The controller owns IK. This module selects seeds, checks continuity and
samples its joint solutions; it never advances an environment.
"""
import os
from dataclasses import dataclass
import numpy as np
from . import geometry

CONTROL_HZ = 25.
MAX_JOINT_SPEED = float(os.environ.get('ROBOICL_POUR_JOINT_SPEED', 5.))
MAX_JOINT_ACCEL = float(os.environ.get('ROBOICL_POUR_JOINT_ACCEL', 10.))
MAX_JOINT_JUMP = 1.5
WAYPOINT_SPACING_M = .02
WAYPOINT_SPACING_DEG = 10.


class PlanFailure(Exception):
    def __init__(self, reason, detail=None):
        self.reason, self.detail = reason, detail
        super().__init__(reason)


@dataclass(frozen=True)
class PathClock:
    distance: float
    speed: float
    acceleration: float

    def positions(self):
        ramp = min(self.speed / self.acceleration, np.sqrt(self.distance / self.acceleration))
        peak = ramp * self.acceleration
        duration = 2*ramp if self.distance < self.speed**2/self.acceleration else self.distance/self.speed+ramp
        count = max(1, int(np.ceil(duration*CONTROL_HZ-1e-9)))
        t = np.arange(1, count+1) / count * duration
        values = np.empty(count)
        accelerating = t < ramp
        cruising = (~accelerating) & (t < duration-ramp)
        braking = ~(accelerating | cruising)
        values[accelerating] = .5*self.acceleration*t[accelerating]**2
        values[cruising] = .5*self.acceleration*ramp**2 + peak*(t[cruising]-ramp)
        values[braking] = self.distance-.5*self.acceleration*(duration-t[braking])**2
        return np.clip(values, 0, self.distance)


def time_path(waypoints):
    path = np.asarray(waypoints, dtype=float)
    knots = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), ord=np.inf, axis=1))]
    if knots[-1] < 1e-6:
        return path[-1:].copy()
    positions = PathClock(float(knots[-1]), MAX_JOINT_SPEED, MAX_JOINT_ACCEL).positions()
    # searchsorted implements the rightmost endpoint convention at duplicate knots.
    segment = np.minimum(np.searchsorted(knots, positions, side='right')-1, len(knots)-2)
    width = knots[segment+1]-knots[segment]
    weight = np.divide(positions-knots[segment], width, out=np.ones_like(positions), where=width!=0)
    result = path[segment] + weight[:, None]*(path[segment+1]-path[segment])
    result[-1] = path[-1]
    return result


def retime(sequence, start_joints):
    return time_path(np.vstack((start_joints, sequence)))


def solve_ik(planner, robot, pose, seed, start_joints):
    random = np.random.default_rng(0)
    first = np.asarray(seed, dtype=float)
    options = [first, np.asarray(start_joints, dtype=float)]
    options.extend(first+random.normal(0., .15, first.size) for _ in range(2))
    for option in options:
        answer = planner.solve_ik_to_joint(option, pose, real_robot_pose=list(robot.entity_origin_pose))
        if answer['status'] == 'Success':
            break
    return answer


def wrap_near(joints, reference):
    q = np.asarray(joints, dtype=float)
    turns = np.rint((np.asarray(reference)-q)/(2*np.pi))
    return q + turns*(2*np.pi)


def check_limits(joints, limits):
    if limits is not None:
        q = np.asarray(joints)
        if not np.all((q >= np.asarray(limits[0])-.001) & (q <= np.asarray(limits[1])+.001)):
            raise PlanFailure('ik_unreachable')


def plan_line(planner, robot, start_joints, start_ee, target_ee, limits=None):
    linear = np.linalg.norm(target_ee[:3, 3]-start_ee[:3, 3])
    angular = geometry.angle_between_deg(start_ee[:3, :3], target_ee[:3, :3])
    count = max(1, int(np.ceil(max(linear/WAYPOINT_SPACING_M, angular/WAYPOINT_SPACING_DEG))))
    chain = [np.asarray(start_joints, dtype=float)]
    for step in range(1, count+1):
        t = step/count
        rotation = geometry.slerp(start_ee[:3, :3], target_ee[:3, :3], t)
        position = (1-t)*start_ee[:3, 3]+t*target_ee[:3, 3]
        target = np.eye(4); target[:3, :3]=rotation; target[:3, 3]=position
        answer = solve_ik(planner, robot, geometry.matrix_to_pose(target), chain[-1], start_joints)
        if answer['status'] != 'Success':
            raise PlanFailure('ik_unreachable', f'no solution at waypoint {step}/{count}, {linear*t:.3f} m along the line')
        q = wrap_near(answer['joint_value'], chain[-1])
        check_limits(q, limits)
        jump = np.linalg.norm(q-chain[-1], ord=np.inf)
        if jump > MAX_JOINT_JUMP:
            raise PlanFailure('ik_jump', f'configuration change at waypoint {step}/{count}, joint jump {jump:.2f} rad')
        chain.append(q)
    return time_path(chain)


def plan(planner, robot, start_joints, start_ee, target_ee, sim_dt, limits=None):
    try:
        return plan_line(planner, robot, start_joints, start_ee, target_ee, limits), 'line'
    except PlanFailure as error:
        if error.reason == 'ik_jump':
            raise PlanFailure('ik_unreachable', error.detail) from error
        raise
