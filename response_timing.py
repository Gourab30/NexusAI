"""Time a single NexusAI answer without logging prompts, passages or outputs."""

from contextlib import contextmanager
from time import perf_counter

from langchain_core.callbacks import BaseCallbackHandler


class ResponseTimer(BaseCallbackHandler):
    """LangChain calls these methods at the start and end of each operation."""

    def __init__(self):
        self.route = None
        self.elapsed = 0.0
        self.first_text = None
        self.title = None
        self._start = None
        self._running = {}
        self.calls = []

    @contextmanager
    def measure_stream(self):
        # A web approval pauses the graph. Count only time inside each stream.
        self._start = perf_counter()
        try:
            yield
        finally:
            self.elapsed += perf_counter() - self._start
            self._start = None

    def mark_text(self, text):
        # Count the first visible text sent to Streamlit, skipping empty chunks.
        if self.first_text is None and text.strip() and self._start is not None:
            self.first_text = self.elapsed + (perf_counter() - self._start)

    @contextmanager
    def measure_title(self):
        start = perf_counter()
        try:
            yield
        finally:
            self.title = perf_counter() - start

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._running[run_id] = ("Groq", perf_counter())

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        name = (serialized or {}).get("name", "")
        if name == "search_pdfs":
            label = "PDF search"
        elif name == "calculator":
            label = "Calculator"
        elif name == "web_search":
            label = "Web search"
        else:
            label = "Other tools"
        self._running[run_id] = (label, perf_counter())

    def _finish(self, result, *, run_id, **kwargs):
        # Parallel tools may finish in a different order from when they started.
        started = self._running.pop(run_id, None)
        if started:
            label, start = started
            self.calls.append((label, perf_counter() - start))

    on_llm_end = _finish
    on_tool_end = _finish
    on_llm_error = _finish
    on_tool_error = _finish

    def breakdown(self):
        """Return a count and total duration for each kind of call."""
        totals = {}
        for label, duration in self.calls:
            count, seconds = totals.get(label, (0, 0.0))
            totals[label] = count + 1, seconds + duration
        return totals
