"""Tests for chunking and the eval rank helper. They load no models.

    .venv/bin/python -m unittest discover tests
"""
import unittest

from lrag.chunking import split_document
from lrag.evaluate import _rank

DOC = "# My Doc\n\nIntro text.\n\n## One\nFirst body.\n\n## Two\nSecond body.\n"


class ChunkingTest(unittest.TestCase):
    def test_split_at_headings_with_prefix(self):
        chunks = split_document(DOC, "a.md")
        self.assertEqual([c["text"] for c in chunks], ["My Doc > One\nFirst body.", "My Doc > Two\nSecond body."])
        self.assertEqual({c["source"] for c in chunks}, {"a.md"})

    def test_intro_is_dropped(self):
        self.assertFalse(any("Intro" in c["text"] for c in split_document(DOC, "a.md")))

    def test_no_headings_or_empty_file(self):
        self.assertEqual(split_document("# Title only\n\nText.", "a.md"), [])
        self.assertEqual(split_document("", "a.md"), [])


class RankTest(unittest.TestCase):
    HITS = [(0.9, {"text": "A > x\nbody"}), (0.8, {"text": "B > y\nbody"})]

    def test_rank(self):
        self.assertEqual(_rank("B > y", self.HITS), 2)
        self.assertIsNone(_rank("C > z", self.HITS))


if __name__ == "__main__":
    unittest.main()
