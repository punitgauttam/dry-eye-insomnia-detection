"""Fast repository-level checks for data linkage and the local RAG corpus."""
import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from rag_core import all_chunks, answer, documents, retrieve  # noqa: E402
from train_clinical_baseline import load_dataset as load_clinical  # noqa: E402
from train_image_baseline import load_and_prepare as load_image_features  # noqa: E402


class DataLoadingTests(unittest.TestCase):
    def test_clinical_data_loads_with_unique_binary_labels(self):
        clinical = load_clinical()
        self.assertEqual(len(clinical), 99)
        self.assertFalse(clinical["ID"].duplicated().any())
        self.assertEqual(set(clinical["DED"].unique()), {0, 1})

    def test_image_features_are_mapped_to_one_row_per_participant(self):
        data, feature_columns = load_image_features()
        self.assertEqual(len(data), 99)
        self.assertEqual(data["participant_id"].nunique(), 99)
        self.assertEqual(len(feature_columns), 24)
        self.assertEqual(set(data["DED"].unique()), {0, 1})

        audit = ROOT / "reports" / "image_baseline" / "participant_label_mapping_audit.csv"
        with audit.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 99)
        self.assertTrue(all(row["label_matches"].lower() == "true" for row in rows))


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = documents()
        cls.chunks = all_chunks("recursive")

    def test_active_corpus_contains_only_successful_non_tfos_documents(self):
        self.assertEqual(len(self.docs), 4)
        self.assertTrue(all("tfos" not in d["document_id"].lower() for d in self.docs))
        self.assertTrue(all(d["extraction_status"] == "success" for d in self.docs))

    def test_retrieval_answer_and_citation_rendering_fields(self):
        hits = retrieve(
            "Which tests are used in a clinical dry eye assessment?",
            self.chunks,
            "hybrid",
            5,
        )
        result = answer("Which tests are used in a clinical dry eye assessment?", hits)
        self.assertFalse(result["abstained"])
        self.assertTrue(result["citations"])
        self.assertTrue(all(c["source_url"].startswith("https://") for c in result["citations"]))
        self.assertTrue(all(c["document_id"] and c["title"] and c["section"] for c in result["citations"]))
        self.assertTrue(all(h["text"] and h["chunk_id"] for h in hits))

    def test_unsupported_personal_threshold_abstains_without_citation(self):
        query = "How many hours of screen time cause dry eye in an individual?"
        result = answer(query, retrieve(query, self.chunks, "hybrid", 5))
        self.assertTrue(result["abstained"])
        self.assertEqual(result["citations"], [])


if __name__ == "__main__":
    unittest.main()
