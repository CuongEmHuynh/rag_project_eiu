"""Kiểm thử graph cộng điểm: hạt giống từ câu hỏi và cộng điểm trong RRF (không cần Neo4j)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import graph_boost as gb  # noqa: E402
import lexical_fusion as lf  # noqa: E402

CATALOG = gb.Catalog(
    persons=[
        {"id": "person:1431110019", "name": "Lương Quân Vương", "mssv": "1431110019", "mssv_new": None, "docs": ["row-a"]},
        {"id": "person:1241210011", "name": "Nguyễn Minh Hoàng", "mssv": "1241210011", "mssv_new": None, "docs": ["row-b"]},
        {"id": "person:1341219034", "name": "Võ Hoàng Duy", "mssv": "1341219034", "mssv_new": "1531210014", "docs": ["row-c"]},
    ],
    docs=[
        {"id": "row-a", "no": "14/QĐ-ĐHQTMĐ-ĐT/2016", "kind": "rut_mon_W"},
        {"id": "row-b", "no": "10/QĐ-ĐHQTMĐ-ĐT/2016", "kind": "rut_mon_W"},
        {"id": "row-c", "no": "23/QĐ-ĐHQTMĐ-ĐT/2016", "kind": "chuyen_diem"},
    ],
)


class TestSeeds(unittest.TestCase):
    def test_full_name_with_diacritics(self):
        s = gb.find_seeds("Sinh viên Lương Quân Vương rút môn nào?", CATALOG)
        self.assertEqual(s.entity_docs, ["row-a"])

    def test_name_without_diacritics_and_lowercase(self):
        self.assertEqual(gb.find_seeds("luong quan vuong rut mon nao", CATALOG).entity_docs, ["row-a"])

    def test_mssv_old_and_new(self):
        self.assertEqual(gb.find_seeds("mã số sinh viên 1241210011 có quyết định gì", CATALOG).entity_docs, ["row-b"])
        self.assertEqual(gb.find_seeds("mssv 1531210014", CATALOG).entity_docs, ["row-c"])

    def test_mssv_must_be_whole_number(self):
        self.assertEqual(gb.find_seeds("mã 12412100119999", CATALOG).entity_docs, [])

    def test_document_number_with_and_without_year(self):
        self.assertEqual(gb.find_seeds("Quyết định số 10/QĐ-ĐHQTMĐ-ĐT/2016 quy định gì", CATALOG).entity_docs, ["row-b"])
        self.assertEqual(gb.find_seeds("quyết định số 23/QĐ-ĐHQTMĐ-ĐT cho phép gì", CATALOG).entity_docs, ["row-c"])

    def test_partial_name_needs_enough_tokens(self):
        self.assertEqual(gb.find_seeds("bạn Vương muốn rút môn", CATALOG).entity_docs, [])       # 1/3 token
        self.assertEqual(gb.find_seeds("Nguyễn Hoàng rút môn gì", CATALOG).entity_docs, [])      # 2/3 < 0,75
        self.assertEqual(gb.find_seeds("Võ Hoàng Duy", CATALOG).entity_docs, ["row-c"])

    def test_unrelated_name_does_not_match(self):
        self.assertEqual(gb.find_seeds("Trần Hữu Khang có được rút môn không", CATALOG).entity_docs, [])

    def test_kind_hint_excludes_entity_docs(self):
        s = gb.find_seeds("Lương Quân Vương rút môn học nhận điểm W", CATALOG)
        self.assertEqual(s.entity_docs, ["row-a"])
        self.assertEqual(s.hint_docs, ["row-b"])                 # cùng loại, trừ văn bản đã là hạt giống thực thể
        self.assertEqual(gb.find_seeds("ai được chuyển điểm", CATALOG).hint_docs, ["row-c"])

    def test_no_signal(self):
        s = gb.find_seeds("quy chế cấp phát văn bằng", CATALOG)
        self.assertEqual((s.entity_docs, s.hint_docs), ([], []))


class TestBoostLists(unittest.TestCase):
    def test_returns_weighted_lists(self):
        gb._CATALOG_CACHE.clear()
        driver = object()
        gb._CATALOG_CACHE[id(driver)] = CATALOG
        out = gb.graph_boost_lists(driver, "Lương Quân Vương rút môn học")
        self.assertEqual(out, [(["row-a"], gb.ENTITY_WEIGHT), (["row-b"], gb.HINT_WEIGHT)])
        self.assertEqual(gb.graph_boost_lists(driver, "Lương Quân Vương rút môn học", use_hint=False), [(["row-a"], gb.ENTITY_WEIGHT)])

    def test_neo4j_failure_degrades_to_empty(self):
        gb._CATALOG_CACHE.clear()

        class Broken:
            def session(self, **kw):
                raise RuntimeError("Neo4j tắt")
        with self.assertLogs("graph_boost", level="WARNING"):
            self.assertEqual(gb.graph_boost_lists(Broken(), "bất kỳ"), [])


class TestBoostInFusedSearch(unittest.TestCase):
    def setUp(self):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams
        lf._INDEX_CACHE.clear()
        self.q = QdrantClient(":memory:")
        self.q.create_collection("t", vectors_config=VectorParams(size=3, distance=Distance.COSINE))
        rows = [  # vector gần truy vấn [1,0,0] nhất là chunk của DOC-X; chunk của DOC-G kém hơn
            (1, [1.0, 0.0, 0.0], "KEY-X", "row-x", "noi dung khong lien quan a"),
            (2, [0.9, 0.1, 0.0], "KEY-X", "row-x", "noi dung khong lien quan b"),
            (3, [0.8, 0.2, 0.0], "KEY-X", "row-x", "noi dung khong lien quan c"),
            (4, [0.2, 0.8, 0.0], "KEY-G", "row-g", "van ban duoc graph nhac toi"),
            (5, [0.0, 0.0, 1.0], "KEY-Z", "row-z", "van ban khac"),
        ]
        self.q.upsert("t", points=[PointStruct(id=i, vector=v, payload={"document_id": d, "source_row_id": r, "text": t})
                                   for i, v, d, r, t in rows])

    def test_boost_lifts_graph_doc_but_keeps_others(self):
        base = [h.id for h in lf.fused_search(self.q, "t", [1, 0, 0], "zzzz", top_k=3, max_per_doc=None)]
        boosted = lf.fused_search(self.q, "t", [1, 0, 0], "zzzz", top_k=3, max_per_doc=None, boost_lists=[(["ROW-G"], 1.0)])
        self.assertNotIn(4, base)
        self.assertIn(4, [h.id for h in boosted])
        self.assertTrue(next(h for h in boosted if h.id == 4).boosted)
        self.assertIn(1, [h.id for h in boosted])               # không loại tài liệu ngoài graph

    def test_empty_or_unknown_boost_is_noop(self):
        a = [h.id for h in lf.fused_search(self.q, "t", [1, 0, 0], "zzzz", top_k=5, max_per_doc=None)]
        b = [h.id for h in lf.fused_search(self.q, "t", [1, 0, 0], "zzzz", top_k=5, max_per_doc=None, boost_lists=[([], 1.0), (["row-none"], 1.0)])]
        self.assertEqual(a, b)

    def test_score_stays_in_unit_interval(self):
        hits = lf.fused_search(self.q, "t", [1, 0, 0], "noi dung", top_k=5, boost_lists=[(["row-x"], 1.0), (["row-g"], 0.5)])
        self.assertTrue(all(0 <= h.score <= 1 for h in hits))


if __name__ == "__main__":
    unittest.main()
