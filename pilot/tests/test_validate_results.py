from pathlib import Path
import tempfile
import unittest

from pilot.validate_results import read_records, validate

BASE = Path(__file__).resolve().parents[1]

def good(**kw):
    return {"id": "case-01", "reponse": "Réponse.", "sources": [{"fichier": "guide.pdf", "page": 1}],
            "statut": "repondu", "duree_ms": 10} | kw

class ContractTests(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(len(read_records(BASE / "exemples-format.json", True)), 2)

    def test_empty_sources_invalid_in_answer(self):
        with self.assertRaises(ValueError):
            validate(good(sources=[]))

    def test_abstention_does_not_claim_source(self):
        with self.assertRaises(ValueError):
            validate(good(statut="absent"))
        validate(good(statut="absent", sources=[]))

    def test_traversal_and_external_sources_invalid(self):
        for name in ("../guide.pdf", "sub/file.pdf", "\\srv\\guide.pdf", "https://x/guide.pdf", "C:guide.pdf"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate(good(sources=[{"fichier": name, "page": 1}]))

    def test_bad_pages(self):
        for page in [0, -1, True, 1.5, "1"]:
            with self.subTest(page=page), self.assertRaises(ValueError):
                validate(good(sources=[{"fichier": "guide.pdf", "page": page}]))

    def test_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows.jsonl"
            p.write_text('{"id":"a","id":"b"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "répété"):
                read_records(p)

    def test_nonfinite_latency(self):
        with self.assertRaises(ValueError):
            validate(good(duree_ms=float("nan")))

if __name__ == "__main__":
    unittest.main()
