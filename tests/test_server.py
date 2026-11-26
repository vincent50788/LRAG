"""Tests for the API server and the LLM fallback. They load no models and call no cloud service.

    .venv/bin/python -m unittest discover tests
"""
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from lrag import llm, server

HITS = [(0.9, {"source": "a.md", "text": "Doc > Section\nBody"})]


def answer(*_):
    yield "model-a", "Hello "
    yield "model-a", "world"


def fail(*_):
    raise llm.LLMError("All models failed.")
    yield  # Makes this function a generator.


class ServerTest(unittest.TestCase):
    def setUp(self):
        # TestClient runs the lifespan only inside a `with` block. These tests do not use one, so no model loads.
        self.client = TestClient(server.app)
        for p in (
            patch.object(server.vector_store, "count", return_value=1),
            patch.object(server.pipeline, "search", return_value=HITS),
            patch.object(server, "API_KEY", ""),
            patch.dict("os.environ", {"GEMINI_API_KEY": "test"}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def post(self, path, body=None, **kw):
        return self.client.post(path, json=body, **kw)

    def test_search(self):
        r = self.post("/search", {"question": "q"})
        self.assertEqual(r.json()["results"][0]["source"], "a.md")

    def test_bad_input(self):
        for body in ({"question": "  "}, {"question": "x" * 2001}, {"question": "q", "k": 0}, {"question": "q", "k": 999}):
            self.assertEqual(self.post("/search", body).status_code, 422, body)

    def test_no_index(self):
        with patch.object(server.vector_store, "count", return_value=0):
            self.assertEqual(self.post("/search", {"question": "q"}).status_code, 503)

    def test_root_redirects_to_docs(self):
        with patch.object(server, "API_KEY", "secret"):
            r = self.client.get("/", follow_redirects=False)
        self.assertEqual((r.status_code, r.headers["location"]), (307, "/docs"))

    def test_api_key(self):
        with patch.object(server, "API_KEY", "secret"):
            self.assertEqual(self.client.get("/health").status_code, 200)
            for path in ("/search", "/ask", "/index"):
                self.assertEqual(self.post(path, {"question": "q"}).status_code, 401, path)
            ok = self.post("/search", {"question": "q"}, headers={"X-API-Key": "secret"})
            self.assertEqual(ok.status_code, 200)

    def test_ask(self):
        with patch.object(server.llm, "stream", answer):
            r = self.post("/ask", {"question": "q"})
        self.assertEqual((r.json()["answer"], r.json()["model"]), ("Hello world", "model-a"))

    def test_ask_stream(self):
        with patch.object(server.llm, "stream", answer):
            text = self.post("/ask", {"question": "q", "stream": True}).text
        events = [line for line in text.splitlines() if line.startswith("event:")]
        self.assertEqual(events, ["event: sources", "event: token", "event: token", "event: done"])

    def test_ask_errors(self):
        with patch.object(server.llm, "stream", fail):
            self.assertEqual(self.post("/ask", {"question": "q"}).status_code, 502)
            self.assertIn("event: error", self.post("/ask", {"question": "q", "stream": True}).text)
        with patch.dict("os.environ", clear=True):
            self.assertEqual(self.post("/ask", {"question": "q"}).status_code, 503)

    def test_index_with_no_chunks(self):
        with patch.object(server.pipeline, "build_index", side_effect=ValueError("No chunks")):
            self.assertEqual(self.post("/index").status_code, 409)


class FallbackTest(unittest.TestCase):
    def run_stream(self, behaviors):
        """behaviors: for each model, a list of text pieces and exceptions."""
        calls = iter(behaviors)

        class Chunk:
            def __init__(self, text):
                self.text = text

        def generate_content_stream(**_):
            for item in next(calls):
                if isinstance(item, Exception):
                    raise item
                yield Chunk(item)

        with patch.object(llm.genai, "Client") as client:
            client.return_value.__enter__.return_value.models.generate_content_stream = generate_content_stream
            yield from llm.stream("q", "context")

    def test_fallback_before_first_piece(self):
        out = list(self.run_stream([[httpx.ReadTimeout("slow")], ["ok"]]))
        self.assertEqual(out, [(llm.FALLBACK_MODEL, "ok")])

    def test_no_fallback_after_first_piece(self):
        got = []
        with self.assertRaises(llm.LLMError):
            for piece in self.run_stream([["partial", httpx.ReadTimeout("slow")], ["repeat"]]):
                got.append(piece)
        self.assertEqual(got, [(llm.CHAT_MODEL, "partial")])


if __name__ == "__main__":
    unittest.main()
