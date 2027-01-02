"""Deterministic timing checks. No Groq key, model download or PDFs needed."""

import unittest
from unittest.mock import patch

from response_timing import ResponseTimer


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch("response_timing.perf_counter"))
        self.timer = ResponseTimer()

    def test_first_real_text_and_separate_title(self):
        self.clock.side_effect = [0, 2, 5, 6, 9]
        with self.timer.measure_stream():
            self.timer.mark_text("  ")
            self.timer.mark_text("Hello")
            self.timer.mark_text(" world")
        with self.timer.measure_title():
            pass
        self.assertEqual(self.timer.first_text, 2)
        self.assertEqual(self.timer.elapsed, 5)
        self.assertEqual(self.timer.title, 3)

    def test_approval_wait_is_excluded(self):
        self.clock.side_effect = [0, 2, 100, 101, 104]
        with self.timer.measure_stream():
            pass
        self.assertIsNone(self.timer.first_text)
        with self.timer.measure_stream():
            self.timer.mark_text("Approved")
        self.assertEqual(self.timer.first_text, 3)
        self.assertEqual(self.timer.elapsed, 6)

    def test_model_calls_and_overlapping_tools(self):
        self.clock.side_effect = [0, 1, 2, 3, 4, 6, 7, 10]
        t = self.timer
        t.on_chat_model_start({}, [], run_id=1)
        t.on_llm_end(None, run_id=1)
        t.on_tool_start({"name": "search_pdfs"}, "secret", run_id=2)
        t.on_tool_start({"name": "calculator"}, "secret", run_id=3)
        t.on_tool_end("secret", run_id=3)
        t.on_tool_end("secret", run_id=2)
        t.on_chat_model_start({}, [], run_id=4)
        t.on_llm_end(None, run_id=4)
        self.assertEqual(t.breakdown(), {
            "Groq": (2, 4), "PDF search": (1, 4), "Other tools": (1, 1)
        })
        self.assertNotIn("secret", str(vars(t)))

    def test_tool_error_and_next_question_are_isolated(self):
        self.clock.side_effect = [0, 3]
        self.timer.on_tool_start({"name": "web_search"}, "", run_id=1)
        self.timer.on_tool_error(RuntimeError(), run_id=1)
        self.assertEqual(self.timer.breakdown(), {"Web search": (1, 3)})
        self.assertEqual(ResponseTimer().breakdown(), {})


if __name__ == "__main__":
    unittest.main()
