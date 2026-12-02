"""Lock the version-skew contract between organize_table TRAIN and LIVE."""

import ast
import unittest

from roboicl.config import load_task, render_official_task_prompt
from roboicl.paths import ROBODOJO


LEGACY_TRAIN_INSTRUCTION = (
    "Place the mouse on the mouse pad, push the keyboard into the frame, "
    "put the figurine on the stand, place the alarm clock on the drawer, "
    "then open the drawer and put all remaining miscellaneous items inside."
)


def _upstream_live_instruction():
    source = ROBODOJO / "task/RoboDojo/tasks/organize_table.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "gen_instruction":
            strings = [
                child.value for child in ast.walk(node)
                if isinstance(child, ast.Constant) and isinstance(child.value, str)
            ]
            if len(strings) == 1:
                return strings[0]
    raise AssertionError("Expected one literal organize_table LIVE instruction")


class OrganizeTableContractTests(unittest.TestCase):
    def test_current_live_instruction_is_an_explicit_legacy_reference_alias(self):
        task = load_task("organize_table")
        live = _upstream_live_instruction()

        self.assertEqual(task["reference_instruction_aliases"]["standard"], [live])
        self.assertNotEqual(live, LEGACY_TRAIN_INSTRUCTION)
        self.assertNotIn("open the drawer", live.lower())
        self.assertNotIn("miscellaneous", live.lower())

    def test_prompt_uses_runtime_four_item_contract_not_stale_web_copy(self):
        task = load_task("organize_table")
        version, source, prompt = render_official_task_prompt(task)

        self.assertIn("726e9aa", version)
        self.assertIn("726e9aabfaa642203722eb126f5eaf0f37f3e1ad", source)
        self.assertIn("four target items", prompt)
        self.assertIn("Do not open the drawer", prompt)
        self.assertNotIn("three miscellaneous items", prompt)


if __name__ == "__main__":
    unittest.main()
