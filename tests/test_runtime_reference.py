import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from roboicl.policy.image_budget import anchored_image_budget, reference_image_count
from roboicl.reference import select_starts
from roboicl.run import (
    build_runtime_reference,
    enforce_reference_selection,
    runtime_reference_source,
)


def _stationary_source(frames):
    pose = np.zeros((frames, 7), dtype=float)
    pose[:, 3] = 1.0
    gripper = np.zeros((frames, 1), dtype=float)
    return {
        **{f"state/{side}_ee_poses": pose.copy() for side in ("left", "right")},
        **{f"action/{side}_ee_poses": pose.copy() for side in ("left", "right")},
        **{f"action/{side}_ee_joint_states": gripper.copy()
           for side in ("left", "right")},
    }


class RuntimeReferenceTest(unittest.TestCase):
    def test_runtime_reference_uses_the_live_prediction_horizon(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "episode.hdf5"
            source.touch()
            with patch("roboicl.reference.build", return_value="built") as build:
                result = build_runtime_reference(
                    "fill_egg_holder", source, root / "reference",
                    {"predict_horizon": 10, "execute_horizon": 10},
                    {"train_chunk_count": 18}, root,
                )
            self.assertEqual(result, "built")
            self.assertEqual(build.call_args.args[4:6], (10, 18))
            self.assertEqual(build.call_args.kwargs, {"source_id": "episode.hdf5"})

    def test_uniform_j18_spans_the_full_valid_trajectory(self):
        starts = select_starts(_stationary_source(200), horizon=10, count=18)

        self.assertEqual(len(starts), 18)
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1], 189)
        self.assertTrue(all(right - left >= 10
                            for left, right in zip(starts, starts[1:])))

    def test_invalid_terminal_window_uses_latest_safe_endpoint(self):
        frames = 61
        source = _stationary_source(frames)
        targets = source["action/left_ee_poses"]
        targets[55:, 0] = 0.04
        states = targets.copy()
        states[1:] = targets[:-1]
        for side in ("left", "right"):
            source[f"state/{side}_ee_poses"] = states.copy()
            source[f"action/{side}_ee_poses"] = targets.copy()

        starts = select_starts(source, horizon=5, count=4)

        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1], 50)
        self.assertTrue(all(right - left >= 5
                            for left, right in zip(starts, starts[1:])))

    def test_j18_b6_triptych_budget_is_48_of_50_images(self):
        budget = anchored_image_budget(
            train_images=36,
            anchor_count=6,
            live_cameras=("cam_head", "cam_left_wrist", "cam_right_wrist"),
            image_layout="triptych",
            retain_latest=True,
        )

        self.assertEqual(budget["max_total_images"], 48)
        self.assertLessEqual(budget["max_total_images"], 50)

    def test_compressed_j24_b12_triptych_budget_is_49_of_50_images(self):
        examples = [
            {"frame": index * 20, "result_frame": index * 20 + 12}
            for index in range(24)
        ]
        reference = {
            "examples": examples,
            "terminal_observation": {"frame": examples[-1]["result_frame"]},
        }
        train_images = reference_image_count(
            reference,
            cameras=("cam_head", "cam_left_wrist", "cam_right_wrist"),
            image_layout="triptych",
            include_result_observations=True,
            compress_train=True,
        )
        budget = anchored_image_budget(
            train_images=train_images,
            anchor_count=12,
            live_cameras=("cam_head", "cam_left_wrist", "cam_right_wrist"),
            image_layout="triptych",
            retain_latest=True,
        )

        self.assertEqual(train_images, 25)
        self.assertEqual(budget["live_max_images"], 24)
        self.assertEqual(budget["max_total_images"], 49)

    def test_runtime_source_requires_exactly_one_hdf5(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train = root / "runtime-data/example/train"
            train.mkdir(parents=True)
            source = train / "episode_0000000.hdf5"
            source.touch()

            self.assertEqual(runtime_reference_source(root, "example"), source)

            (train / "episode_0000001.hdf5").touch()
            with self.assertRaisesRegex(FileNotFoundError, "found 2"):
                runtime_reference_source(root, "example")

    def test_reference_selection_enforcement_matches_source_and_starts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "archive.json"
            reference = root / "reference"
            reference.mkdir()
            archive.write_text(json.dumps({
                "one_shot_references": [{
                    "task": "example",
                    "selected_action_starts": [0, 20, 40],
                    "source": {"sha256": "a" * 64},
                }],
            }))
            (reference / "train_reference_bundle.json").write_text(json.dumps({
                "episodes": [{"selected_action_starts": [0, 20, 40]}],
                "unrelated_bundle_field": "intentionally-not-checked",
            }))

            result = enforce_reference_selection(
                "example", 1, reference, archive,
                [{"path": str(root / "episode.hdf5"), "sha256": "a" * 64, "available": True}],
            )

            self.assertEqual(result["selected_action_starts"], [0, 20, 40])
            self.assertEqual(result["source_sha256"], "a" * 64)

    def test_reference_selection_enforcement_rejects_a_different_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "archive.json"
            reference = root / "reference"
            reference.mkdir()
            archive.write_text(json.dumps({
                "one_shot_references": [{
                    "task": "example", "selected_action_starts": [0, 20],
                    "source": {"sha256": "a" * 64},
                }],
            }))
            (reference / "train_reference_bundle.json").write_text(json.dumps({
                "episodes": [{"selected_action_starts": [0, 21]}],
            }))

            with self.assertRaisesRegex(ValueError, "differ from archive"):
                enforce_reference_selection(
                    "example", 1, reference, archive,
                    [{"path": str(root / "episode.hdf5"), "sha256": "a" * 64, "available": True}],
                )

    def test_reference_selection_enforcement_rejects_a_different_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "archive.json"
            reference = root / "reference"
            reference.mkdir()
            archive.write_text(json.dumps({
                "one_shot_references": [{
                    "task": "example",
                    "selected_action_starts": [0, 20],
                    "source": {"sha256": "a" * 64},
                }],
            }))
            (reference / "train_reference_bundle.json").write_text(json.dumps({
                "episodes": [{"selected_action_starts": [0, 20]}],
            }))

            with self.assertRaisesRegex(ValueError, "SHA256 differs from archive"):
                enforce_reference_selection(
                    "example", 1, reference, archive,
                    [{"path": str(root / "episode.hdf5"), "sha256": "b" * 64, "available": True}],
                )

    def test_experiment_reference_archive_is_not_bundled(self):
        self.assertFalse(Path("configs/references").exists())


if __name__ == "__main__":
    unittest.main()
