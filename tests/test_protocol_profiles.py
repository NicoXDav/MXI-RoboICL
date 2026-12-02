import json
import re
import tempfile
import unittest
from pathlib import Path

from roboicl.config import load_adaptive_horizons, load_profile, load_task, task_names
from roboicl.policy.dialogue_policy import load_config


EXPECTED_PROTOCOLS = {
    "zero_shot_b25.json": ("your-model", 0, 0, 25, False, False, False),
    "zero_shot_b25_cache_extensions.json": ("your-model", 0, 0, 25, True, True, False),
    "zero_shot_b25_v2_cache_extensions.json": ("your-model", 0, 0, 25, True, True, False),
    "one_shot_j12_b12_cache_extensions.json": ("your-model", 1, 12, 12, True, True, False),
    "one_shot_j18_b6_cache_extensions.json": ("your-model", 1, 18, 6, True, True, False),
    "zero_shot_b50.json": ("your-model", 0, 0, 50, False, False, False),
    "one_shot_j12_b12.json": ("your-model", 1, 12, 12, False, False, False),
    "one_shot_j18_b6.json": ("your-model", 1, 18, 6, False, False, False),
    "one_shot_j18_b12.json": ("your-model", 1, 18, 12, False, False, False),
    "one_shot_j24_b12.json": ("your-model", 1, 24, 12, False, False, False),
}

OPERATIONAL_HINT_TASKS = {
    "arrange_largest_number", "classify_objects", "fasten_screws", "fill_egg_holder", "hang_mugs",
    "insert_key", "make_kong", "make_toast", "organize_table", "pack_objects_into_box",
    "play_stacking_toy", "plug_in_charger", "push_T", "sweep_blocks",
    "imitate_sorting_sequence", "sort_nesting_dolls_by_size",
    "pour_balls_into_vase", "pour_by_language",
    "pour_liquid_into_cup", "store_laptop_and_headphones",
}


class MaintainedProtocolTest(unittest.TestCase):
    def test_removed_profile_options_are_not_silently_ignored(self):
        source = Path("configs/protocols/one_shot_j18_b6_cache_extensions.json")
        cases = [
            ("profile", "adaptive_horizon_overrides", {"fill_egg_holder": 48}),
            ("harness", "train_horizon", 24),
            ("harness", "live_anchor_horizon", 24),
            ("harness", "fixed_predict_horizon", False),
        ]
        for location, field, value in cases:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                profile = json.loads(source.read_text())
                target = profile if location == "profile" else profile["harness_overrides"]
                target[field] = value
                path = Path(directory) / "profile.json"
                path.write_text(json.dumps(profile))
                with self.assertRaisesRegex(ValueError, 'Removed horizon|fixed_predict_horizon=true'):
                    load_profile(path)

    def test_release_guidance_profile_switch_was_replaced_by_task_notes(self):
        source = Path("configs/protocols/one_shot_j18_b6_cache_extensions.json")
        with tempfile.TemporaryDirectory() as directory:
            profile = json.loads(source.read_text())
            profile["harness_overrides"]["release_relation_guidance"] = True
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError, "replaced by.*task_note"):
                load_profile(path)

    def test_all_protocol_task_combinations_use_fixed_shared_horizons(self):
        shared = json.loads(Path("configs/shared_harness.json").read_text())
        horizons = load_adaptive_horizons()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "harness.json"
            for filename in EXPECTED_PROTOCOLS:
                profile = load_profile(Path("configs/protocols") / filename)
                self.assertEqual(profile["task_horizons"], horizons)
                for task, horizon in horizons.items():
                    with self.subTest(profile=filename, task=task):
                        task_config = json.loads((Path("configs/tasks") / f"{task}.json").read_text())
                        harness = {**shared, **profile["harness_overrides"],
                                   **task_config.get("harness_overrides", {}),
                                   "task_note": task_config["task_note"],
                                   "predict_horizon": horizon, "execute_horizon": horizon}
                        path.write_text(json.dumps(harness))
                        config = load_config(path)
                        self.assertIs(config.fixed_predict_horizon, True)
                        self.assertEqual(config.predict_horizon, config.execute_horizon)
                        self.assertEqual(config.task_note, task_config["task_note"])
                        self.assertFalse(hasattr(config, "train_horizon"))
                        self.assertFalse(hasattr(config, "live_anchor_horizon"))

    def test_only_maintained_provider_profiles_are_published(self):
        directory = Path("configs/protocols")
        self.assertEqual({path.name for path in directory.glob("*.json")},
                         set(EXPECTED_PROTOCOLS))

        for filename, expected in EXPECTED_PROTOCOLS.items():
            (model, shots, train_chunks, live_anchors,
             cache_options, cache_breakpoints, compress_train) = expected
            profile = load_profile(directory / filename)
            harness = profile["harness_overrides"]
            self.assertIs(harness.get("fixed_predict_horizon", True), True)
            self.assertEqual(profile["model"], model)
            self.assertEqual(profile["shot_count"], shots)
            self.assertEqual(profile["train_chunk_count"], train_chunks)
            self.assertEqual(harness["live_anchor_count"], live_anchors)
            self.assertNotIn("release_relation_guidance", harness)
            self.assertEqual(harness["provider_prompt_cache_options"], cache_options)
            self.assertEqual(harness["provider_prompt_cache_breakpoints"], cache_breakpoints)
            self.assertEqual(harness.get("compress_train", False), compress_train)
            self.assertFalse(harness.get("compress_live", False))
            if shots:
                self.assertEqual(profile["train_reference_strategy"], "uniform")
                self.assertNotIn("train_reference_selection", profile)
            else:
                self.assertNotIn("train_reference_strategy", profile)

    def test_only_reviewed_tasks_have_operational_notes(self):
        for task in task_names():
            note = load_task(task)["task_note"]
            with self.subTest(task=task):
                if task in OPERATIONAL_HINT_TASKS:
                    self.assertEqual(note, note.strip())
                    self.assertTrue(note)
                else:
                    self.assertEqual(note, "")

    def test_task_notes_do_not_expose_reward_implementation_language(self):
        prohibited_phrases = {"mean_score", "standard_scores", "random_scores", "layout_ids",
                              "result.json", "provenance.json", "label_", "qpos",
                              "benchmark", "checker", "evaluator", "functional point",
                              "irreversible", "native", "percentage", "reward",
                              "rising edge", "score", "threshold", "trigger"}
        for task in task_names():
            note = load_task(task)["task_note"].lower()
            with self.subTest(task=task):
                for phrase in prohibited_phrases:
                    self.assertNotIn(phrase, note)

    def test_task_notes_do_not_repeat_official_documentation_sentences(self):
        def sentences(text):
            return {
                re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()
                for sentence in re.split(r"(?<=[.!?])\s+", text)
                if sentence.strip()
            }

        for task in task_names():
            task_config = load_task(task)
            documentation = task_config["official_task_documentation"]
            official_text = [documentation["description"]]
            official_text.extend(item["condition"] for item in documentation["scoring"])
            official_sentences = set().union(*(sentences(text) for text in official_text))
            note_sentences = sentences(task_config["task_note"])
            with self.subTest(task=task):
                self.assertFalse(note_sentences & official_sentences)


if __name__ == "__main__":
    unittest.main()
