"""Offline checks for LIVE episode progress and home/origin prompt semantics."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from roboicl.policy.dialogue_policy import GRIPPER_GUIDANCE, Model


CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def _observation(step, maximum):
    meta = {"step": step}
    if maximum is not None:
        meta["max_episode_steps"] = maximum
    observation = {
        "instruction": "Complete the visible task and return to origin.",
        "astra_meta": meta,
        "state": {
            "left_arm_joint_state": [0.0] * 6,
            "left_ee_joint_state": [0.4],
            "left_ee_pose": [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
            "right_arm_joint_state": [0.0] * 6,
            "right_ee_joint_state": [0.5],
            "right_ee_pose": [-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
        },
        "vision": {
            camera: {"color": np.full((8, 8, 3), step, dtype=np.uint8)}
            for camera in CAMERAS
        },
    }
    camera = {
        "intrinsic_matrix": [[4.0, 0.0, 4.0], [0.0, 4.0, 4.0], [0.0, 0.0, 1.0]],
        "camera_to_environment": [[1.0, 0.0, 0.0, 0.0],
                                  [0.0, 1.0, 0.0, 0.0],
                                  [0.0, 0.0, 1.0, 1.0],
                                  [0.0, 0.0, 0.0, 1.0]],
        "shape": [8, 8, 3],
    }
    wrists = {name: json.loads(json.dumps(camera))
              for name in ("cam_left_wrist", "cam_right_wrist")}
    observation["astra_meta"]["wrist_calibration_context"] = {
        "schema": "robodojo.live_wrist_calibration.v1",
        "source": "TEST_RUNTIME",
        "reference_step": step,
        "cameras": wrists,
        "sample": {"step": step, "state": observation["state"],
                   "cameras": wrists},
    }
    if step == 0:
        observation["astra_meta"]["head_calibration_context"] = {
            "source": "TEST_RUNTIME",
            "head_reference": camera,
            "initial_sample": {"step": 0, "state": observation["state"],
                               "head": camera},
            "camera_source": "synthetic test calibration",
        }
    return observation


class DialogueEpisodePromptTests(unittest.TestCase):
    def test_fixed_horizon_is_default_in_prompt_schema_and_validator(self):
        for horizon in (1, 10, 24, 48, 64):
            with self.subTest(horizon=horizon), tempfile.TemporaryDirectory() as directory:
                model = self._model(directory, {
                    'predict_horizon': horizon, 'execute_horizon': horizon,
                    'live_anchor_count': 6, 'live_retain_latest': True,
                    'feedback_frames': 1,
                })
                self.assertIs(model.dialogue_config.fixed_predict_horizon, True)
                schema = model._tools()[0]['parameters']['properties']['actions']
                self.assertEqual((schema['minItems'], schema['maxItems']), (horizon, horizon))
                self.assertIn(f'Predict exactly {horizon} steps', model.base_prompt)
                self.assertNotIn('Predict 1..', model.base_prompt)
                self.assertNotIn('use shorter action chunks', model.base_prompt)
                self.assertNotIn('LIVE_EXECUTION_WINDOW', model.base_prompt)
                self.assertEqual(type(model.live_memory).__name__, 'LiveTrajectoryMemory')
                model.update_obs(_observation(0, 700))
                row = [0] * 6 + [1] + [0] * 6 + [1]
                self.assertEqual(len(model._convert_tensor([row] * horizon, model.archive[0]['state'])), horizon)
                for invalid_length in (0, horizon - 1, horizon + 1):
                    with self.assertRaisesRegex(ValueError, f'exactly {horizon}'):
                        model._convert_tensor([row] * invalid_length, model.archive[0]['state'])

    def test_removed_horizons_and_dynamic_mode_fail_at_load(self):
        for field in ('train_horizon', 'live_anchor_horizon', 'adaptive_horizon_overrides'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(TypeError, field):
                    self._model(directory, {field: 24})
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'fixed_predict_horizon=true'):
                self._model(directory, {'fixed_predict_horizon': False})

    def _model(self, directory, harness=None):
        harness_path = ""
        if harness is not None:
            path = os.path.join(directory, "harness.json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(harness, stream)
            harness_path = path
        environment = {
            "ASTRA_API_KEY": "offline",
            "ASTRA_LOG_DIR": directory,
            "ASTRA_DEMO_MANIFEST": "",
            "ASTRA_HARNESS_CONFIG": harness_path,
        }
        context = patch.dict(os.environ, environment, clear=False)
        context.start()
        self.addCleanup(context.stop)
        return Model({})

    def test_live_observation_includes_episode_progress(self):
        with tempfile.TemporaryDirectory(prefix="roboicl-dialogue-prompt-") as directory:
            model = self._model(directory)
            model.update_obs(_observation(0, 1050))
            model.update_obs(_observation(384, 1050))

            rendered = json.loads(model._observations([384])[0]["text"])

            self.assertEqual(rendered["observation_step"], 384)
            self.assertEqual(rendered["current_step"], 384)
            self.assertEqual(rendered["max_episode_steps"], 1050)
            self.assertEqual(rendered["remaining_episode_steps"], 666)
            self.assertEqual(rendered["robot_state"], model.archive[384]["state"])

    def test_reproduction_profile_can_omit_placement_and_episode_progress(self):
        with tempfile.TemporaryDirectory(prefix="roboicl-dialogue-prompt-") as directory:
            model = self._model(directory, {
                "include_supported_placement_guidance": False,
                "include_episode_progress": False,
            })
            model.update_obs(_observation(0, 1050))
            model.update_obs(_observation(384, 1050))
            rendered = json.loads(model._observations([384])[0]["text"])

            self.assertEqual(set(rendered), {"observation_step", "robot_state"})
            self.assertEqual(rendered["observation_step"], 384)
            self.assertNotIn("For supported placement", model.base_prompt)
            self.assertIn("Plans are not evidence of execution or success.", model.base_prompt)

        with tempfile.TemporaryDirectory(prefix="roboicl-dialogue-prompt-") as directory:
            model = self._model(directory)
            self.assertIn("For supported placement", model.base_prompt)

    def test_live_observation_step_cannot_regress(self):
        with tempfile.TemporaryDirectory(prefix="roboicl-dialogue-prompt-") as directory:
            model = self._model(directory)
            model.update_obs(_observation(0, 1050))
            model.update_obs(_observation(384, 1050))

            # Re-delivery of the current observation is an allowed idempotent retry.
            model.update_obs(_observation(384, 1050))
            self.assertEqual(model.step, 384)

            with self.assertRaisesRegex(
                ValueError, "Stale observation step 0; latest accepted step is 384"
            ):
                model.update_obs(_observation(0, 1050))

            self.assertEqual(model.step, 384)
            self.assertEqual(set(model.archive), {0, 384})

    def test_missing_or_changed_episode_limit_is_not_silently_prompted(self):
        with tempfile.TemporaryDirectory(prefix="roboicl-dialogue-prompt-") as directory:
            model = self._model(directory)
            model.update_obs(_observation(0, 1050))
            model.update_obs(_observation(1, 900))

            with self.assertRaisesRegex(ValueError, "inconsistent LIVE episode progress"):
                model._observations([1])

        with tempfile.TemporaryDirectory(prefix="roboicl-dialogue-prompt-") as directory:
            model = self._model(directory)
            model.update_obs(_observation(0, None))

            with self.assertRaisesRegex(ValueError, "Missing, invalid"):
                model._observations([0])

    def test_fixed_prompt_uses_general_operation_guidance(self):
        with tempfile.TemporaryDirectory(prefix="roboicl-dialogue-prompt-") as directory:
            prompt = self._model(directory).base_prompt
        self.assertIn("Continue until the environment ends the episode.", prompt)
        self.assertIn("Use the left arm in the robot's left workspace", prompt)
        self.assertIn("Do not cross the arms.", prompt)
        self.assertIn("Keep both arms in the selected elbow-up configuration", prompt)
        self.assertIn(GRIPPER_GUIDANCE, prompt)
        self.assertIn("withdraw along a short collision-free path", prompt)
        self.assertIn("verify after withdrawal", prompt)
        self.assertIn("upright orientation is not required", prompt)

    def test_task_note_is_in_episode_opening_user_prompt(self):
        note = "Keep this task-specific relation and release rule local to this task."
        with tempfile.TemporaryDirectory(prefix="roboicl-dialogue-prompt-") as directory:
            official = "<OFFICIAL_TASK_DOCUMENTATION>test</OFFICIAL_TASK_DOCUMENTATION>"
            model = self._model(directory, {
                "task_note": note,
                "official_task_documentation_version": "test-v1",
                "official_task_documentation_source": "https://example.invalid/task",
                "official_task_prompt": official,
            })
            self.assertNotIn("TASK NOTE:", model.base_prompt)
            self.assertNotIn(note, model.base_prompt)
            model.update_obs(_observation(0, 1050))
            model._initialize()

            task_prefix = model.messages[0]["content"][0]["text"]
            self.assertEqual(task_prefix.count(note), 1)
            self.assertLess(task_prefix.index("TASK:\n"), task_prefix.index("TASK NOTE:\n"))
            self.assertLess(task_prefix.index(note), task_prefix.index(official))
            self.assertNotIn(note, model.prompt)

        with tempfile.TemporaryDirectory(prefix="roboicl-dialogue-prompt-") as directory:
            model = self._model(directory, {"task_note": ""})
            model.update_obs(_observation(0, 1050))
            model._initialize()
            self.assertNotIn("TASK NOTE:", model.base_prompt)
            self.assertNotIn("TASK NOTE:", model.messages[0]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
