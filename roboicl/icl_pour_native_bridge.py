"""Native RoboDojo EpisodeAPI bridge for the task-local pour R candidate.

This module is imported inside the official simulator-owner episode hook.  It
does not open a model connection and never reads task objects, reward or score.
All physical work is expressed as joint targets and committed through the
official ``env.take_action`` boundary one native step at a time.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import cv2
import numpy as np


CAMERAS = {
    "head": "cam_head",
    "wrist_l": "cam_left_wrist",
    "wrist_r": "cam_right_wrist",
}
GRIPPER_STEPS = 8
CONTROL_HZ = 25.0
MAX_ZERO_STEP_TOOLS_PER_OBSERVATION = 6


class WireContractError(ValueError):
    pass


def _plain(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _native_array(value: Any, *, dtype: Any = float) -> np.ndarray:
    """Convert simulator values, including CUDA tensors, without implicit CUDA numpy."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _joint_limits(value: Any, dof: int) -> np.ndarray:
    """Normalize RoboDojo's native [dof,2] limits to the planner's [2,dof]."""
    limits = _native_array(value)
    if limits.shape == (dof, 2):
        limits = limits.T
    elif limits.shape != (2, dof):
        raise ValueError(f"official joint limits must be [{dof},2] or [2,{dof}]")
    if (not np.isfinite(limits).all() or
            np.any(limits[0] > limits[1])):
        raise ValueError("invalid official joint limits")
    return limits.copy()


def _pose_matrix(pose7: Any) -> np.ndarray:
    pose = np.asarray(pose7, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("invalid pose7")
    norm = float(np.linalg.norm(pose[3:]))
    if not np.isfinite(norm) or abs(norm - 1.0) > 1e-3:
        raise ValueError("pose quaternion is not normalized")
    qw, qx, qy, qz = pose[3:] / norm
    rotation = np.array([
        [1 - 2 * (qy*qy + qz*qz), 2 * (qx*qy - qz*qw), 2 * (qx*qz + qy*qw)],
        [2 * (qx*qy + qz*qw), 1 - 2 * (qx*qx + qz*qz), 2 * (qy*qz - qx*qw)],
        [2 * (qx*qz - qy*qw), 2 * (qy*qz + qx*qw), 1 - 2 * (qx*qx + qy*qy)],
    ])
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = pose[:3]
    return result


def _png(rgb: Any) -> bytes:
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
        raise ValueError("camera RGB must be uint8 HxWx3/4")
    if image.shape[2] == 3:
        encoded_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        encoded_image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    ok, encoded = cv2.imencode(".png", encoded_image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return encoded.tobytes()


class NativeArm:
    def __init__(self, api: "ICLPourEpisodeAPI", tag: str, robot: Any):
        self.api = api
        self.tag = tag
        self.robot = robot
        self.home_joints = self.joints().copy()
        if not hasattr(robot, "gripper_bias"):
            raise ValueError(f"official TCP offset unavailable for {tag}")
        offset = float(robot.gripper_bias)
        if not np.isfinite(offset) or not 0 < offset < .5:
            raise ValueError(f"invalid official TCP offset for {tag}")
        ee_to_tcp = np.eye(4)
        ee_to_tcp[0, 3] = offset
        self.tcp_to_ee = np.linalg.inv(ee_to_tcp)
        self.gripper_target = self._commanded_gripper()
        key = self.api.rm.process_name(robot.arm_name)
        try:
            joint_target = np.asarray(self.api.initial_state[key], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"official commanded joint state unavailable for {tag}") from exc
        if joint_target.shape != self.joints().shape or not np.isfinite(joint_target).all():
            raise ValueError(f"invalid official commanded joint state for {tag}")
        self.joint_target = joint_target.copy()

    def _commanded_gripper(self) -> float:
        key = self.api.rm.process_name(self.robot.gripper_name)
        try:
            raw = self.api.initial_state[key]
            value = float(raw[0])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"official commanded gripper state unavailable for {self.tag}") from exc
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"invalid official commanded gripper state for {self.tag}")
        return value

    def joints(self) -> np.ndarray:
        return _native_array(self.api.rm.get_joint(self.robot, env_idx_list=[0])[0])

    def ee(self) -> np.ndarray:
        pose = _native_array(self.api.rm.get_real_endpose(
            self.robot, is_relative=False)[0]).copy()
        return _pose_matrix(pose)

    def tcp(self) -> np.ndarray:
        return self.ee() @ np.linalg.inv(self.tcp_to_ee)

    def gripper(self) -> float:
        return float(self.gripper_target)


class ICLPourEpisodeAPI:
    """Task-local pour planner API backed by one official RoboDojo environment."""

    def __init__(self, env: Any, *, icl_pour_numerics_root: Path,
                 on_native_step: Callable[[int, Mapping[str, Any], Mapping[str, Any]], None] | None = None,
                 receipt_path: Path | None = None,
                 initial_observation: Mapping[str, Any] | None = None):
        if int(getattr(env, "num_envs", 0)) != 1:
            raise ValueError("ICL pour bridge requires exactly one native environment")
        self.env = env
        self.rm = env.robot_manager
        self.icl_pour_numerics_root = Path(icl_pour_numerics_root).resolve()
        from roboicl.pour_route.numerics import geometry, motion
        from roboicl.pour_route.numerics.contract import NoDepth
        self.geometry = geometry
        self.motion = motion
        self._NoDepth = NoDepth
        self.on_native_step = on_native_step
        self.receipt_path = Path(receipt_path) if receipt_path else None
        self.environment_origin = _native_array(
            self.rm.scene.env_origins[0]) if hasattr(self.rm, "scene") else np.zeros(3)
        if self.environment_origin.shape != (3,) or not np.isfinite(self.environment_origin).all():
            raise ValueError("official environment origin unavailable")
        self.initial_observation = dict(initial_observation) if initial_observation is not None else env.get_obs()
        self.initial_state = self.initial_observation.get("state") or {}
        robots = {robot.arm_name.split("_")[0]: robot for robot in self.rm.robot_list
                  if getattr(robot, "type", None) == "target"}
        if set(robots) != {"left", "right"}:
            raise ValueError("ICL pour bridge requires the official dual X5 arms")
        self.arms = {tag: NativeArm(self, tag, robot) for tag, robot in robots.items()}
        for tag, arm in self.arms.items():
            try:
                _joint_limits(self.rm.get_joint_limits(
                    arm.robot, env_idx_list=[0])[0], len(arm.joints()))
            except ValueError as exc:
                raise ValueError(f"official joint limits unavailable for {tag}: {exc}") from exc

    def _receipt(self, event: Mapping[str, Any]) -> None:
        if self.receipt_path is None:
            return
        self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        with self.receipt_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_plain(event), allow_nan=False, separators=(",", ":")) + "\n")

    @property
    def over(self) -> bool:
        return bool(self.env.is_episode_end())

    def sim_time_left(self) -> float:
        remaining = max(0, int(self.env.step_lim) - int(self.env.take_action_cnt[0]))
        return remaining / CONTROL_HZ

    def arm(self, tag: str) -> NativeArm:
        if tag not in self.arms:
            raise ValueError("arm must be left or right")
        return self.arms[tag]

    def planner(self, tag: str) -> Any:
        robot = self.arm(tag).robot
        return self.rm.planner[robot.robot_name]

    def joint_limits(self, tag: str) -> np.ndarray:
        arm = self.arm(tag)
        return _joint_limits(
            self.rm.get_joint_limits(arm.robot, env_idx_list=[0])[0], len(arm.joints()))

    def robot_base_pose(self, tag: str) -> list[float]:
        pose = _native_array(self.arm(tag).robot.entity_origin_pose).copy()
        _pose_matrix(pose)
        pose[:3] += self.environment_origin
        return pose.tolist()

    def validate_variant(self, variant: str) -> None:
        for tag in self.arms:
            planner = self.planner(tag)
            required = ["solve_ik_to_joint"]
            if variant in ("B", "R"):
                required += ["motion_planner", "_build_joint_state", "ee_link", "frame_bias"]
            missing = [name for name in required if not hasattr(planner, name)]
            if missing:
                raise ValueError(f"native planner for {tag} lacks: {','.join(missing)}")

    def sync_commanded_state(self, observation: Mapping[str, Any] | None = None) -> None:
        """Refresh persistent command targets after any intervening ordinary act.

        ``home_joints`` intentionally remains the episode-start baseline.
        Measured joints are never substituted for commanded targets here.
        """
        current = dict(observation) if observation is not None else self.env.get_obs()
        state = current.get("state") or {}
        updates = {}
        for tag, arm in self.arms.items():
            joint_key = self.rm.process_name(arm.robot.arm_name)
            grip_key = self.rm.process_name(arm.robot.gripper_name)
            try:
                joints = np.asarray(state[joint_key], dtype=float)
                grip = float(state[grip_key][0])
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError(f"official commanded proprio unavailable for {tag}") from exc
            if joints.shape != arm.joints().shape or not np.isfinite(joints).all():
                raise ValueError(f"invalid official commanded joint target for {tag}")
            if not np.isfinite(grip) or not 0 <= grip <= 1:
                raise ValueError(f"invalid official commanded gripper target for {tag}")
            updates[tag] = (joints, grip)
        for tag, (joints, grip) in updates.items():
            self.arms[tag].joint_target = joints.copy()
            self.arms[tag].gripper_target = grip

    def observe(self) -> dict[str, Any]:
        obs = self.env.get_obs()
        png, cameras = {}, {}
        for public, native in CAMERAS.items():
            image = obs["vision"][native]["color"]
            encoded = _png(image)
            try:
                camera_id = self.env.camera_manager.camera_names[0].index(native)
                camera = self.env.camera_manager.cameras[0][camera_id]
            except (AttributeError, IndexError, ValueError) as exc:
                raise ValueError(f"camera unavailable: {native}") from exc
            position, quaternion = camera.get_world_pose(camera_axes="usd")
            position = _native_array(position)
            quaternion = _native_array(quaternion)
            transform = _pose_matrix(np.r_[position, quaternion])
            # USD camera axes are +X right, +Y up, -Z forward. The planner's
            # ray tools require OpenCV +X right, +Y down, +Z forward.
            transform[:3, :3] = transform[:3, :3] @ np.diag([1.0, -1.0, -1.0])
            intrinsics = _native_array(self.env.camera_manager.get_camera_intrinsics(
                camera_id, env_id=0))
            height, width = np.asarray(image).shape[:2]
            if tuple(camera.get_resolution()) != (width, height):
                raise ValueError(f"camera resolution mismatch: {native}")
            if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
                raise ValueError(f"invalid camera intrinsics: {native}")
            calibration = {
                "intrinsics": intrinsics.tolist(),
                "extrinsics_world": transform.tolist(),
                "size": [int(width), int(height)],
            }
            # The frozen tools use native names internally, while the public
            # manual uses head/wrist aliases.  Both point at the same bytes and
            # calibration; neither adds another observation source.
            png[public] = png[native] = encoded
            cameras[public] = cameras[native] = calibration
        return {"png": png, "cameras": cameras, "depth": self._NoDepth(),
                "proprio": _plain(obs.get("state", {}))}

    def _action(self, targets: Mapping[str, np.ndarray]) -> dict[str, Any]:
        action = {}
        for tag, arm in self.arms.items():
            # Unmentioned arms retain the most recently synchronized commanded
            # target; measured servo jitter must never become a new command.
            joints = np.asarray(targets.get(tag, arm.joint_target), dtype=float)
            if joints.shape != arm.joints().shape or not np.isfinite(joints).all():
                raise ValueError(f"invalid joint target for {tag}")
            action[self.rm.process_name(arm.robot.arm_name)] = joints.tolist()
            action[self.rm.process_name(arm.robot.gripper_name)] = [float(arm.gripper_target)]
        return action

    def _step(self, targets: Mapping[str, np.ndarray]) -> bool:
        if self.over:
            return False
        before = int(self.env.take_action_cnt[0])
        action = self._action(targets)
        self.env.take_action(action)
        after = int(self.env.take_action_cnt[0])
        if after != before + 1:
            raise RuntimeError("official native step was not consumed exactly once")
        for tag, arm in self.arms.items():
            arm.joint_target = np.asarray(action[self.rm.process_name(arm.robot.arm_name)], dtype=float)
        obs = self.env.get_obs()
        self._receipt({"event": "native_joint_step", "step": after, "action": action})
        if self.on_native_step is not None:
            self.on_native_step(after, obs, deepcopy(action))
        return True

    def run(self, sequences: Mapping[str, Any]) -> bool:
        if not isinstance(sequences, Mapping) or not sequences or set(sequences) - set(self.arms):
            raise ValueError("sequences must contain one or both arms")
        arrays = {tag: np.asarray(sequence, dtype=float) for tag, sequence in sequences.items()}
        for tag, array in arrays.items():
            if array.ndim != 2 or array.shape[1:] != self.arm(tag).joints().shape or not np.isfinite(array).all():
                raise ValueError(f"invalid joint sequence for {tag}")
        count = max(len(array) for array in arrays.values())
        if count <= 0:
            raise ValueError("joint sequences must be nonempty")
        if count > int(self.env.step_lim) - int(self.env.take_action_cnt[0]):
            return False
        for index in range(count):
            targets = {tag: array[min(index, len(array) - 1)] for tag, array in arrays.items()}
            if not self._step(targets):
                return False
        return True

    def hold(self, steps: int) -> bool:
        if type(steps) is not int or steps < 0:
            raise ValueError("hold steps must be a nonnegative integer")
        targets = {tag: arm.joint_target.copy() for tag, arm in self.arms.items()}
        for _ in range(steps):
            if not self._step(targets):
                return False
        return True

    def set_gripper(self, arm: NativeArm, value: float) -> bool:
        if arm not in self.arms.values() or isinstance(value, bool) or not np.isfinite(value):
            raise ValueError("invalid gripper command")
        arm.gripper_target = float(np.clip(value, 0, 1))
        return self.hold(GRIPPER_STEPS)

    def move_tcp(self, arm: NativeArm, target: Any, feedback: dict[str, Any]) -> int:
        if arm not in self.arms.values() or not isinstance(feedback, dict):
            raise ValueError("invalid move_tcp call")
        target = np.asarray(target, dtype=float)
        feedback.update(plan_ok=False, plan_fail_reason=None, workspace_limited=False,
                        settled=False, settle_steps=0)
        if target.shape != (4, 4) or not np.isfinite(target).all():
            feedback["plan_fail_reason"] = "ik_unreachable"
            return 2
        from roboicl.pour_route.numerics.contract import WORKSPACE, SETTLE_MAX_STEPS, SETTLE_TOL_RAD
        if any(not WORKSPACE[axis][0] <= target[index, 3] <= WORKSPACE[axis][1]
               for index, axis in enumerate("xyz")):
            feedback.update(plan_fail_reason="workspace_limit", workspace_limited=True)
            return 2
        start = arm.joints()
        planner = self.planner(arm.tag)
        limits = _joint_limits(
            self.rm.get_joint_limits(arm.robot, env_idx_list=[0])[0], len(start))
        robot = type("RobotBase", (), {"entity_origin_pose": self.robot_base_pose(arm.tag)})()
        try:
            sequence = self.motion.plan_line(planner, robot, start, arm.ee(),
                                             target @ arm.tcp_to_ee, limits)
        except self.motion.PlanFailure as failure:
            feedback.update(plan_fail_reason=failure.reason, plan_detail=failure.detail)
            return 2
        if not self.run({arm.tag: sequence}):
            feedback["plan_fail_reason"] = "episode_over"
            return 2
        settle = 0
        while (not self.over and settle < SETTLE_MAX_STEPS and
               np.max(np.abs(arm.joints() - sequence[-1])) > SETTLE_TOL_RAD):
            if not self.hold(1):
                break
            settle += 1
        reached = arm.tcp()
        feedback.update(
            plan_ok=True,
            reached_tcp=self.geometry.matrix_to_pose(reached),
            error_m=float(np.linalg.norm(reached[:3, 3] - target[:3, 3])),
            error_deg=float(self.geometry.angle_between_deg(reached[:3, :3], target[:3, :3])),
            settled=bool(np.max(np.abs(arm.joints() - sequence[-1])) <= SETTLE_TOL_RAD),
            settle_steps=settle,
        )
        return 0

    def estimate_tcp_chain(self, arm: NativeArm, stages: list[Any]) -> dict[str, Any]:
        if arm not in self.arms.values() or not isinstance(stages, list):
            raise ValueError("invalid estimate_tcp_chain call")
        q, ee = arm.joints().copy(), arm.ee().copy()
        planner = self.planner(arm.tag)
        robot = type("RobotBase", (), {"entity_origin_pose": self.robot_base_pose(arm.tag)})()
        limits = _joint_limits(
            self.rm.get_joint_limits(arm.robot, env_idx_list=[0])[0], len(q))
        counts = []
        try:
            for target in stages:
                target = np.asarray(target, dtype=float)
                sequence = self.motion.plan_line(planner, robot, q, ee,
                                                 target @ arm.tcp_to_ee, limits)
                counts.append(len(sequence))
                q, ee = np.asarray(sequence[-1]), target @ arm.tcp_to_ee
        except (ValueError, self.motion.PlanFailure) as error:
            return {"plan_ok": False, "plan_fail_reason": getattr(error, "reason", "ik_unreachable"),
                    "stage_steps": counts, "motion_executed": False}
        return {"plan_ok": True, "plan_fail_reason": None, "stage_steps": counts,
                "estimated_steps": sum(counts), "motion_executed": False}


class ICLPourToolRegistry:
    """Load only the frozen pour task tools, with planned_transfer only in B."""

    def __init__(self, icl_pour_numerics_root: Path, variant: str):
        if variant != "R":
            raise ValueError("This candidate supports the evaluated R route only")
        from roboicl.pour_route import tools
        self.root = Path(icl_pour_numerics_root).resolve()
        self.commands = {
            command['name']: (tools, deepcopy(command))
            for command in tools.ICL_POUR_TOOL['commands']
        }

    def is_budget(self, command: str) -> bool:
        if command not in self.commands:
            raise WireContractError(f"command not enabled for this variant: {command}")
        return bool(self.commands[command][1].get("budget"))

    @staticmethod
    def _arguments(spec: dict[str, Any], supplied: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(supplied, Mapping):
            raise WireContractError("arguments must be an object")
        allowed = {item["name"] for item in spec.get("args", [])}
        if set(supplied) - allowed:
            raise WireContractError("unexpected tool arguments: " + ",".join(sorted(set(supplied) - allowed)))
        result = dict(supplied)
        for item in spec.get("args", []):
            name = item["name"]
            if name not in result:
                if "default" in item:
                    result[name] = item["default"]
                elif item.get("required") or item.get("positional"):
                    raise WireContractError(f"missing tool argument: {name}")
            if name not in result:
                continue
            converter = {"float": float, "int": int, "str": str}.get(item.get("type"))
            try:
                if converter is not None:
                    if isinstance(result[name], bool) and converter is not str:
                        raise ValueError
                    result[name] = converter(result[name])
            except (TypeError, ValueError) as exc:
                raise WireContractError(f"invalid tool argument: {name}") from exc
            if "choices" in item and result[name] not in item["choices"]:
                raise WireContractError(f"unsupported value for {name}")
        return result

    def dispatch(self, api: ICLPourEpisodeAPI, command: str,
                 arguments: Mapping[str, Any]) -> tuple[dict[str, Any], int, bool]:
        if command not in self.commands:
            raise WireContractError(f"command not enabled for this variant: {command}")
        module, spec = self.commands[command]
        parsed = self._arguments(spec, arguments)
        from roboicl.pour_route.numerics.contract import BadRequest
        try:
            returned = module.icl_run_pour_tool(api, command, parsed)
            if isinstance(returned, tuple):
                result, exit_code = returned
            else:
                result, exit_code = returned, 0
        except BadRequest as error:
            result, exit_code = {"plan_ok": False, "plan_fail_reason": "bad_request",
                                 "plan_detail": str(error)}, 1
        if not isinstance(result, dict) or type(exit_code) is not int or exit_code not in (0, 1, 2):
            raise RuntimeError("ICL pour tool returned an invalid result")
        return _plain(result), exit_code, bool(spec.get("budget"))


class ICLPourNativeMessageBridge:
    """Validate the frozen wire object and execute it synchronously on the native owner."""

    def __init__(self, api: ICLPourEpisodeAPI, *, variant: str,
                 registry: ICLPourToolRegistry | None = None):
        if variant not in ("A", "B", "R"):
            raise ValueError("variant must be A or B")
        self.api = api
        self.variant = variant
        self.api.validate_variant(variant)
        self.registry = registry or ICLPourToolRegistry(api.icl_pour_numerics_root, variant)
        self.seen_call_ids: set[str] = set()
        self.zero_step_by_reference: dict[int, int] = {}

    def handle(self, request: Mapping[str, Any]) -> dict[str, Any]:
        required = {"kind", "call_id", "reference_step", "variant", "command", "arguments"}
        if not isinstance(request, Mapping) or set(request) != required:
            raise WireContractError("invalid icl_pour_command fields")
        if request["kind"] != "icl_pour_command" or request["variant"] != self.variant:
            raise WireContractError("wire kind or variant mismatch")
        call_id = request["call_id"]
        if not isinstance(call_id, str) or not call_id or call_id in self.seen_call_ids:
            raise WireContractError("call_id must be unique and nonempty")
        step = int(self.api.env.take_action_cnt[0])
        if type(request["reference_step"]) is not int or request["reference_step"] != step:
            raise WireContractError("stale reference_step")
        command = request["command"]
        if not isinstance(command, str) or not command:
            raise WireContractError("command must be nonempty")
        is_budget = self.registry.is_budget(command) if hasattr(self.registry, "is_budget") else False
        if not is_budget and self.zero_step_by_reference.get(step, 0) >= MAX_ZERO_STEP_TOOLS_PER_OBSERVATION:
            raise WireContractError("zero-step tool allowance exhausted for this observation")
        self.api.sync_commanded_state()
        self.seen_call_ids.add(call_id)
        result, exit_code, budget = self.registry.dispatch(self.api, command, request["arguments"])
        end = int(self.api.env.take_action_cnt[0])
        if not budget and end != step:
            raise RuntimeError("read-only ICL pour command consumed native steps")
        if end == step:
            self.zero_step_by_reference[step] = self.zero_step_by_reference.get(step, 0) + 1
        response = {"kind": "icl_pour_result", "call_id": call_id,
                    "start_step": step, "end_step": end,
                    "result": result, "exit_code": exit_code}
        self.api._receipt({"event": "icl_pour_command", "variant": self.variant,
                           "command": command, **response})
        return response
