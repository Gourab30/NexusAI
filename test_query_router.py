"""Test the routing rules without starting the app or calling Groq."""

import unittest

from query_router import choose_route


class QueryRouterTests(unittest.TestCase):
    def check(self, questions, expected, mode="Auto"):
        scope = {"mode": mode, "files": ["Shop.pdf"]}
        for text in questions:
            with self.subTest(question=text):
                self.assertEqual(choose_route(text, scope)[0], expected)

    def test_clear_document_questions(self):
        self.check([
            "What is E-Commerce according to my PDF?",
            "Explain B2B based on my uploaded file.",
            "Summarise my uploaded document.",
            "Summarize this PDF",
            "Compare the selected PDFs",
            "What does my document say about B2C?",
            "What is B2B in my notes?",
            "Use my PDF to explain the term.",
            "What is in the PDF? If not in the PDF, say so.",
        ], "pdf")

    def test_document_exclusions(self):
        for mode in ("Auto", "Always"):
            self.check([
                "Explain this WITHOUT USING MY PDF.",
                "Don’t use the PDF to answer this.",
                "Do not search my uploaded file.",
                "Ignore my notes. What is a mouse?",
                "Not in PDF", "No PDF please", "Do not use any PDF",
                "Don’t search in my PDF",
            ], "skip_pdf", mode)

    def test_ordinary_and_ambiguous_questions(self):
        self.check([
            "What is a PDF?", "How do I upload a PDF?", "What is a mouse?",
            "Is PDF better than DOCX?", "What are its advantages?",
            "What about B2C?", "Explain it based on my PDF.",
            "Hello, what is the weather?", "Find today's prices online",
            "Explain the steps for 3 × 4", "2 + 3 * 4", "2 ** 10", "1/2/2026", "3 + 4!",
            "2 + 3; print(456)", "12 * 5 USD", "123456789012345678 * 3",
        ], "model")

    def test_local_calculations(self):
        for text, a, op, b in [
            ("Calculate 25 × 12", 25, "multiply", 12),
            ("What is 234 multiplied by 56?", 234, "multiply", 56),
            (" 3.4    minus  -1 ", 3.4, "subtract", -1),
            ("−8 ÷ 0", -8, "divide", 0),
            ("0.1 + .2", .1, "add", .2),
        ]:
            with self.subTest(text=text):
                route, args = choose_route(text, {})
                self.assertEqual(route, "calculator")
                self.assertEqual(args, {"a": a, "operation": op, "b": b})

    def test_modes(self):
        self.check(["Hi", "12 * 5", "Summarise my PDF"], "always", "Always")
        self.check(["Summarize my PDF"], "model", "Off")
        self.check(["hi", "Hello!", "HEY THERE"], "greeting", "Off")
        self.assertEqual(choose_route("Summarise my PDF", {})[0], "model")


if __name__ == "__main__":
    unittest.main()
