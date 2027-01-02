"""Offline graph tests. No Groq requests, model download, or real chat database."""

import importlib.util
import sqlite3
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command

import vector_store
from agentic_rag import ROUTE_KEY, pdf_scope, search_pdfs
from citation_checker import METADATA_KEY
from response_timing import ResponseTimer


def request(name="search_pdfs", **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}])


def reply(text):
    return AIMessage(content=text)


class AgentTests(unittest.TestCase):
    def setUp(self):
        # Import a fresh graph with an isolated checkpointer and scripted model.
        db = sqlite3.connect(":memory:", check_same_thread=False)
        self.addCleanup(db.close)
        self.model = Mock()
        self.model.bind_tools.return_value = self.model
        path = Path(__file__).with_name("langgraph_chatbot.py")
        spec = importlib.util.spec_from_file_location("offline_chatbot", path)
        bot = importlib.util.module_from_spec(spec)
        with patch("langchain_groq.ChatGroq", return_value=self.model), \
             patch("dotenv.load_dotenv"), patch("sqlite3.connect", return_value=db):
            spec.loader.exec_module(bot)
        self.graph = bot.chatbot
        self.config = {"configurable": {"thread_id": "study"}}
        self.web = self.enterContext(patch("tools.DDGS"))
        self.web.return_value.text.return_value = []
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(vector_store, "STORE_DIR", Path(folder)))

        # Exercise the real archive format, FAISS, BM25 and citation checker.
        vector = np.zeros((1, 384), dtype="float32")
        vector[0, 0] = 1
        self.embed = self.enterContext(patch("hybrid_search.embed_texts", return_value=vector))
        for filename, text in [("Shop.pdf", "B2B connects firms. SAMPLE-42"),
                               ("Other.pdf", "Only in file two. PRIVATE-99")]:
            index = faiss.IndexFlatIP(384)
            index.add(vector)
            chunk = Document(page_content=text, metadata={"source": filename, "page": 1})
            self.doc = vector_store.add_document("study", {
                "filename": filename, "index": index, "chunks": [chunk],
            })

    def ask(self, question, *steps, selected=(), mode="Auto"):
        self.model.invoke.side_effect = steps
        state = self.graph.invoke({
            "messages": [HumanMessage(content=question)],
            "pdf_scope": pdf_scope(self.doc, selected, mode),
            "document_context": "",
        }, self.config)
        return state["messages"][-1]

    def bound(self, index=-1):
        return [t.name for t in self.model.bind_tools.call_args_list[index].args[0]]

    def test_direct_answer_skips_search_even_with_pdfs(self):
        answer = self.ask("Hello, how are you?", reply("Hi"))
        self.assertIn("search_pdfs", self.bound())
        self.assertEqual(answer.response_metadata[ROUTE_KEY], [])
        self.assertNotIn(METADATA_KEY, answer.response_metadata)
        self.embed.assert_not_called()

    def test_calculator_does_not_search_documents(self):
        answer = self.ask("Explain twelve times five",
                          request("calculator", a=12, b=5, operation="multiply"),
                          reply("60"))
        self.assertEqual(self.model.invoke.call_args.args[0][-1].content, "60.0")
        self.assertEqual(answer.response_metadata[ROUTE_KEY], ["Calculator"])
        self.embed.assert_not_called()

    def test_local_answers_skip_the_model_and_survive_reload(self):
        timer = ResponseTimer()
        self.config["callbacks"] = [timer]
        greeting = self.ask("Hello!")
        self.assertIn("Hello", greeting.content)
        answer = self.ask("What is 234 × 56?")
        self.assertEqual(answer.content, "13104")
        self.assertEqual(answer.response_metadata[ROUTE_KEY], ["Calculator"])
        self.assertEqual(timer.breakdown()["Calculator"][0], 1)
        self.assertNotIn("Groq", timer.breakdown())
        self.model.invoke.assert_not_called()
        self.embed.assert_not_called()
        saved = self.graph.get_state(self.config).values["messages"]
        self.assertEqual([m.content for m in saved if isinstance(m, AIMessage)],
                         [greeting.content, "13104"])

    def test_local_zero_division_and_decimals(self):
        self.assertIn("Division by zero", self.ask("Calculate 8 / 0").content)
        self.assertEqual(self.ask("0.1 + 0.2").content, "0.3")
        self.model.invoke.assert_not_called()

    def test_explicit_pdf_goes_to_retrieval_before_the_model(self):
        question = "What is B2B according to my PDF?"
        answer = self.ask(question, reply("Business trading [Shop.pdf, Page 1]"),
                          selected=["Shop.pdf"])
        self.embed.assert_called_once_with([question])
        self.model.invoke.assert_called_once()
        prompt = self.model.invoke.call_args.args[0][0].content
        self.assertIn("SAMPLE-42", prompt)
        self.assertNotIn("PRIVATE-99", prompt)
        self.assertEqual(len(answer.response_metadata[METADATA_KEY]["matched"]), 1)
        self.assertEqual(answer.response_metadata[ROUTE_KEY], ["PDF search"])

    def test_follow_up_still_uses_the_model_and_a_rewritten_query(self):
        self.ask("Summarise my document", reply("B2B [Shop.pdf, Page 1]"))
        self.model.invoke.reset_mock()
        self.embed.reset_mock()
        self.ask("What are its advantages?", request(query="advantages of B2B"),
                 reply("See [Shop.pdf, Page 1]"))
        self.embed.assert_called_once_with(["advantages of B2B"])
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_explicit_opt_out_wins_over_always_for_just_one_question(self):
        self.ask("Summarize my PDF", reply("PAST_QUOTE [Shop.pdf, Page 1]"))
        self.embed.reset_mock()
        self.ask("Explain without using my PDF", reply("General answer"), mode="Always")
        self.assertNotIn("search_pdfs", self.bound())
        self.assertNotIn("PAST_QUOTE", str(self.model.invoke.call_args))
        self.embed.assert_not_called()
        self.ask("Compare the files", reply("[Shop.pdf, Page 1]"), mode="Always")
        self.embed.assert_called_once()

    def test_opt_out_blocks_even_an_unexpected_pdf_call(self):
        self.ask("Do not use my uploaded PDF", request(query="B2B"), reply("OK"))
        self.assertNotIn("search_pdfs", self.bound(0))
        self.assertNotIn("search_pdfs", self.bound(1))
        self.embed.assert_not_called()

    def test_explicit_pdf_request_respects_off_and_missing_files(self):
        self.ask("Summarize my PDF", reply("Enable search."), mode="Off")
        self.assertNotIn("search_pdfs", self.bound())
        self.doc = None
        self.ask("Summarize my PDF", reply("Upload a file."))
        self.assertNotIn("search_pdfs", self.bound())
        self.embed.assert_not_called()

    def test_exclusion_survives_web_approval_pause(self):
        self.ask("Search online without using my PDF", request("web_search", query="B2B"))
        self.web.assert_not_called()
        self.assertNotIn("search_pdfs", self.bound())
        self.model.invoke.side_effect = [reply("No results.")]
        self.graph.invoke(Command(resume={"approved": True}), self.config)
        self.web.return_value.text.assert_called_once()
        self.assertNotIn("search_pdfs", self.bound())
        self.embed.assert_not_called()

    def test_auto_pdf_retry_shares_the_existing_limit(self):
        self.ask("According to my PDF, explain B2B", request(query="business trading"),
                 reply("B2B [Shop.pdf, Page 1]"))
        self.assertEqual(self.embed.call_count, 2)
        self.assertEqual(self.model.invoke.call_count, 2)
        self.assertNotIn("search_pdfs", self.bound())

    def test_model_can_choose_query_but_not_paths_files_or_thread(self):
        schema = convert_to_openai_tool(search_pdfs)["function"]["parameters"]
        self.assertEqual(list(schema["properties"]), ["query"])
        answer = self.ask("What about B2B?", request(query="B2B business deals"),
                          reply("Firms trade. [Shop.pdf, Page 1] [Other.pdf, Page 1]"),
                          selected=["Shop.pdf"])
        self.embed.assert_called_once_with(["B2B business deals"])
        prompt = self.model.invoke.call_args.args[0][0].content
        self.assertIn("SAMPLE-42", prompt)
        self.assertNotIn("PRIVATE-99", prompt)
        report = answer.response_metadata[METADATA_KEY]
        self.assertEqual(report["matched"][0]["source"], "Shop.pdf")
        self.assertEqual(report["invalid"], ["[Other.pdf, Page 1]"])

    def test_always_searches_both_files_before_first_model_call(self):
        answer = self.ask("Compare", reply("[Shop.pdf, Page 1] [Other.pdf, Page 1]"),
                          selected=["Shop.pdf", "Other.pdf"], mode="Always")
        self.embed.assert_called_once_with(["Compare"])
        self.assertEqual(self.model.invoke.call_count, 1)
        self.assertEqual(len(answer.response_metadata[METADATA_KEY]["matched"]), 2)

    def test_off_and_no_document_do_not_offer_search(self):
        self.ask("What is a PDF?", reply("A file format."), mode="Off")
        self.assertNotIn("search_pdfs", self.bound())
        self.doc = None
        self.ask("My PDF?", reply("Please add a file."))
        self.assertNotIn("search_pdfs", self.bound())
        self.embed.assert_not_called()

    def test_new_turn_cannot_reuse_old_passages(self):
        self.ask("B2B", reply("[Shop.pdf, Page 1]"), mode="Always")
        answer = self.ask("Next", reply("[Shop.pdf, Page 1]"), mode="Off")
        prompt = self.model.invoke.call_args.args[0]
        self.assertFalse(any(isinstance(m, ToolMessage) for m in prompt))
        self.assertNotIn("SAMPLE-42", str(prompt))
        self.assertEqual(answer.response_metadata[METADATA_KEY]["matched"], [])

    def test_second_query_is_last_and_absence_keeps_receipts(self):
        answer = self.ask("What about Japan?", request(query="capital of Japan"),
                          request(query="Japanese capital city"), reply("No answer in the excerpts."))
        self.assertEqual(self.embed.call_count, 2)
        self.assertNotIn("search_pdfs", self.bound())
        self.assertEqual(answer.response_metadata[ROUTE_KEY], ["PDF search", "PDF search"])
        self.assertEqual(len(answer.response_metadata[METADATA_KEY]["retrieved"]), 2)
        self.web.assert_not_called()

    def test_parallel_and_duplicate_queries_do_not_repeat_search(self):
        batch = request(query="b2b")
        batch.tool_calls.append({"name": "search_pdfs", "args": {"query": "Trade"}, "id": "call_2"})
        self.ask("B2B?", batch, request(query=" B2B "), reply("Business trading."))
        self.embed.assert_called_once_with(["b2b"])
        messages = self.graph.get_state(self.config).values["messages"]
        self.assertEqual(sum(isinstance(m, ToolMessage) for m in messages), 3)

    def test_malformed_pages_cannot_be_used_for_an_answer(self):
        with patch("agentic_rag.hybrid_context", return_value='[{"page": 0}]'):
            answer = self.ask("What is B2B?", mode="Always")
        self.model.invoke.assert_not_called()
        self.assertIn("readable passages", answer.content)
        self.assertNotIn(METADATA_KEY, answer.response_metadata)

    def test_a_missing_selected_pdf_never_falls_back_to_all(self):
        answer = self.ask("Compare", selected=["Missing.pdf"], mode="Always")
        self.assertIn("couldn't search", answer.content)
        self.embed.assert_not_called()
        self.model.invoke.assert_not_called()

    def test_citations_from_both_searches_are_available_on_completion(self):
        first = [{"source": "Shop.pdf", "page": 1, "content": "Business trading"}]
        second = [{"source": "Other.pdf", "page": 1, "content": "A supplier"}]
        with patch("agentic_rag.hybrid_context", side_effect=[first, second]):
            self.ask("Compare", request(query="trade"), request(query="supplier"),
                     reply("[Shop.pdf, Page 1] [Other.pdf, Page 1]"))
        messages = self.graph.get_state(self.config).values["messages"]
        report = messages[-1].response_metadata[METADATA_KEY]
        self.assertEqual(len(report["matched"]), 2)
        self.assertTrue(all(m.artifact is None for m in messages if isinstance(m, ToolMessage)))

    def test_another_thread_cannot_read_this_archive(self):
        self.config["configurable"]["thread_id"] = "different"
        answer = self.ask("What is B2B?", mode="Always")
        self.assertIn("couldn't search", answer.content)
        self.embed.assert_not_called()
        self.model.invoke.assert_not_called()

    def test_denial_does_not_execute_web_or_lose_current_citations(self):
        self.ask("Check web too", request("web_search", query="B2B"), mode="Always")
        self.assertTrue(self.graph.get_state(self.config).tasks[0].interrupts)
        self.web.assert_not_called()
        self.model.invoke.side_effect = [reply("From the PDF. [Shop.pdf, Page 1]")]
        state = self.graph.invoke(Command(resume={"approved": False}), self.config)
        answer = state["messages"][-1]
        self.web.assert_not_called()
        self.assertNotIn("web_search", self.bound())
        self.assertEqual(answer.response_metadata[ROUTE_KEY], ["PDF search"])
        self.assertEqual(len(answer.response_metadata[METADATA_KEY]["matched"]), 1)

    def test_web_waits_for_approval(self):
        self.ask("Search the web", request("web_search", query="B2B"))
        self.web.assert_not_called()
        self.model.invoke.side_effect = [reply("No results.")]
        state = self.graph.invoke(Command(resume={"approved": True}), self.config)
        self.web.return_value.text.assert_called_once()
        self.assertEqual(state["messages"][-1].response_metadata[ROUTE_KEY], ["Web search"])
        self.embed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
