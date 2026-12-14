"""Kiểm thử BM25 + RRF. Chạy từ thư mục services:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lexical_fusion as lf  # noqa: E402


class TestText(unittest.TestCase):
    def test_fold_removes_diacritics_and_case(self):
        self.assertEqual(lf.fold("Nguyễn  Minh Hoàng ĐÀO"), "nguyen minh hoang dao")

    def test_tokenize_drops_single_chars(self):
        self.assertEqual(lf.tokenize("Số 10/QĐ-A b"), ["so", "10", "qd"])


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.ix = lf.BM25Index(["a", "b", "c"], ["sinh viên Lương Quân Vương rút môn học",
                                               "sinh viên Nguyễn Minh Hoàng chuyển điểm",
                                               "quy chế cấp phát văn bằng chứng chỉ"])

    def test_keyword_hits_right_doc_without_diacritics(self):
        self.assertEqual(self.ix.search("luong quan vuong")[0][0], "a")
        self.assertEqual(self.ix.search("văn bằng")[0][0], "c")

    def test_unknown_terms_return_empty(self):
        self.assertEqual(self.ix.search("zzzz"), [])

    def test_top_n_and_order_descending(self):
        res = self.ix.search("sinh viên", top_n=2)
        self.assertEqual(len(res), 2)
        self.assertGreaterEqual(res[0][1], res[1][1])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            lf.BM25Index(["a"], [])


class TestRRF(unittest.TestCase):
    def test_exact_scores(self):
        out = dict(lf.reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
        self.assertAlmostEqual(out["a"], 1 / 61)
        self.assertAlmostEqual(out["b"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(out["c"], 1 / 62)

    def test_item_in_both_lists_wins(self):
        self.assertEqual(lf.reciprocal_rank_fusion([["a", "b"], ["b", "c"]])[0][0], "b")

    def test_weights_change_order(self):
        out = lf.reciprocal_rank_fusion([["a"], ["b"]], weights=[1, 3])
        self.assertEqual(out[0][0], "b")

    def test_tie_is_deterministic_first_list_first(self):
        out = lf.reciprocal_rank_fusion([["a", "b"], ["b", "a"]])
        self.assertEqual([x for x, _ in out], ["a", "b"])

    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            lf.reciprocal_rank_fusion([["a"]], weights=[1, 2])


class TestCap(unittest.TestCase):
    def test_cap(self):
        g = {"x1": "A", "x2": "A", "x3": "A", "y1": "B"}
        self.assertEqual(lf.cap_per_group(["x1", "x2", "x3", "y1"], g.get, 2), ["x1", "x2", "y1"])
        self.assertEqual(lf.cap_per_group(["x1", "x2", "x3"], g.get, None), ["x1", "x2", "x3"])


class TestFusedSearchWithQdrantMemory(unittest.TestCase):
    def setUp(self):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams
        lf._INDEX_CACHE.clear()
        self.q = QdrantClient(":memory:")
        self.q.create_collection("t", vectors_config=VectorParams(size=3, distance=Distance.COSINE))
        rows = [  # (id, vector, document_id, retrieval_text)
            (1, [1, 0, 0], "DOC-A", "quyết định chung về học vụ"),
            (2, [0.9, 0.1, 0], "DOC-A", "quy định học vụ khác"),
            (3, [0.8, 0.2, 0], "DOC-A", "học vụ thêm một đoạn nữa"),
            (4, [0, 1, 0], "DOC-B", "sinh viên Lương Quân Vương mã 1431110019 rút môn học"),
            (5, [0, 0, 1], "DOC-C", "văn bản không liên quan"),
        ]
        self.q.upsert("t", points=[PointStruct(id=i, vector=v, payload={"document_id": d, "retrieval_text": t,
                                                                         "No": "10/QĐ", "chunk_index": i})
                                   for i, v, d, t in rows])

    def test_bm25_rescues_chunk_dense_ranks_low(self):
        # Vector câu hỏi gần DOC-A, nhưng từ khóa chỉ có ở chunk 4 (DOC-B).
        hits = lf.fused_search(self.q, "t", [1, 0, 0], "Lương Quân Vương", top_k=3, max_per_doc=None)
        ids = [h.id for h in hits]
        self.assertIn(4, ids)
        h4 = next(h for h in hits if h.id == 4)
        self.assertEqual(h4.bm25_rank, 1)

    def test_payload_normalized_for_legacy_consumers(self):
        hit = lf.fused_search(self.q, "t", [1, 0, 0], "học vụ", top_k=1)[0]
        self.assertIn("chunk_text", hit.payload)
        self.assertEqual(hit.payload["doc_id"], "DOC-A")
        self.assertEqual(hit.payload["doc_no"], "10/QĐ")
        self.assertTrue(0 <= hit.score <= 1)

    def test_max_per_doc(self):
        hits = lf.fused_search(self.q, "t", [1, 0, 0], "học vụ", top_k=5, max_per_doc=2)
        docs = [h.payload["document_id"] for h in hits]
        self.assertLessEqual(docs.count("DOC-A"), 2)

    def test_allowed_doc_ids_case_insensitive(self):
        hits = lf.fused_search(self.q, "t", [1, 0, 0], "học vụ", top_k=5, allowed_doc_ids=["doc-b"], max_per_doc=None)
        self.assertTrue(hits)
        self.assertTrue(all(h.payload["document_id"] == "DOC-B" for h in hits))

    def test_no_keyword_match_falls_back_to_dense(self):
        hits = lf.fused_search(self.q, "t", [0, 0, 1], "zzzz", top_k=1)
        self.assertEqual(hits[0].id, 5)
        self.assertIsNone(hits[0].bm25_rank)

    def test_parent_records_ignored_by_index(self):
        from qdrant_client.models import PointStruct
        self.q.upsert("t", points=[PointStruct(id=9, vector=[0, 0, 1], payload={
            "document_id": "DOC-P", "retrieval_text": "tu khoa rieng biet", "record_type": "parent"})])
        lf._INDEX_CACHE.clear()
        self.assertEqual(lf.get_lexical_index(self.q, "t").bm25.search("rieng biet"), [])


class TestRagPayloadV1(unittest.TestCase):
    """Schema thật trên máy chủ: văn bản ở `text` (thuần), tên/số hiệu chỉ ở document_summary/document_no,
    document_id = KeyFileId, source_row_id = Id của CSV (cũng là Document.id trong Neo4j)."""

    def setUp(self):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams
        lf._INDEX_CACHE.clear()
        self.q = QdrantClient(":memory:")
        self.q.create_collection("t", vectors_config=VectorParams(size=3, distance=Distance.COSINE))

        def payload(doc, row, summary, no, text):
            return {"schema_version": "rag_payload_v1", "document_id": doc, "source_row_id": row, "document_summary": summary,
                    "document_no": no, "text": text, "section_title": "Điều 1", "chunk_index": 0,
                    "storage": {"object_key": f"host/{doc}.pdf"}}
        self.q.upsert("t", points=[
            PointStruct(id=1, vector=[1, 0, 0], payload=payload("KEY-A", "ROW-A", "Quyết định cho sinh viên Lương Quân Vương - 1431110019", "56/QĐ", "Cho phép rút môn học")),
            PointStruct(id=2, vector=[0, 1, 0], payload=payload("KEY-B", "ROW-B", "Quyết định chuyển điểm cho sinh viên Phạm Ngọc Thy - 1341210012", "25/QĐ", "Chuyển điểm các môn đã học")),
        ])

    def test_lexical_text_includes_summary_and_number(self):
        t = lf.lexical_text(self.q.retrieve("t", [1])[0].payload)
        self.assertIn("Lương Quân Vương", t)
        self.assertIn("56/QĐ", t)

    def test_bm25_finds_name_that_exists_only_in_summary(self):
        hits = lf.fused_search(self.q, "t", [0, 1, 0], "luong quan vuong", top_k=1)   # vector nghiêng về văn bản B
        self.assertEqual(hits[0].id, 1)
        self.assertEqual(hits[0].bm25_rank, 1)

    def test_allowed_ids_match_source_row_id_case_insensitive(self):
        hits = lf.fused_search(self.q, "t", [1, 0, 0], "sinh viên", top_k=5, allowed_doc_ids=["row-b"], max_per_doc=None)
        self.assertEqual({h.payload["document_id"] for h in hits}, {"KEY-B"})

    def test_normalize_payload_aliases(self):
        p = lf.normalize_payload(self.q.retrieve("t", [1])[0].payload)
        self.assertEqual(p["chunk_text"], "Cho phép rút môn học")
        self.assertEqual(p["doc_id"], "KEY-A")
        self.assertEqual(p["doc_no"], "56/QĐ")
        self.assertIn("1431110019", p["summary"])
        self.assertEqual(p["file_url"], "host/KEY-A.pdf")


if __name__ == "__main__":
    unittest.main()
