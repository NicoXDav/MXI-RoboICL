"""Fixed-call LIVE history still records interrupted execution faithfully."""
import json
import unittest

from roboicl.policy.trajectory_memory import LiveTrajectoryMemory


def observation(step):
    return {"role": "user", "content": [{"type": "input_text", "text": f"RGB {step}"}]}


def call_items(call_id, predicted, executed):
    return [
        {"type": "function_call", "call_id": call_id, "name": "act",
         "arguments": json.dumps({"actions": [[0] * 14] * predicted})},
        {"type": "function_call_output", "call_id": call_id,
         "output": json.dumps({"predicted_steps": predicted, "executed_steps": executed})},
    ]


class FixedCallMemoryTests(unittest.TestCase):
    def test_interrupted_chunk_is_not_padded_or_merged_into_another_call(self):
        memory = LiveTrajectoryMemory(3, retain_latest=True)
        memory.configure(90)
        first = call_items("first", 10, 10)
        interrupted = call_items("interrupted", 10, 2)
        memory.capture(0, 10, first)
        memory.capture(10, 12, interrupted)

        rendered = memory.render(observation(0), 12, observation)

        self.assertEqual(memory.stats["retained_intervals"], [[0, 10], [10, 12]])
        calls = [item for item in rendered if item.get("type") == "function_call"]
        receipts = [item for item in rendered if item.get("type") == "function_call_output"]
        self.assertEqual(calls, [first[0], interrupted[0]])
        self.assertEqual(receipts, [first[1], interrupted[1]])
        self.assertEqual(rendered[-1], observation(12))
        self.assertNotIn("LIVE_EXECUTION_WINDOW", json.dumps(rendered))

    def test_zero_step_rejection_consumes_no_anchor(self):
        memory = LiveTrajectoryMemory(3, retain_latest=True)
        memory.configure(90)
        self.assertFalse(memory.capture(0, 0, call_items("rejected", 10, 0)))
        self.assertEqual(memory.stats["captured_chunks"], 0)
        memory.capture(0, 10, call_items("accepted", 10, 10))
        self.assertEqual(memory.stats["retained_intervals"], [[0, 10]])


if __name__ == "__main__":
    unittest.main()
