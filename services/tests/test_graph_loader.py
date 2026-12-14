"""Kiểm thử phần phân tích của graph_loader (không cần Neo4j)."""
import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import graph_loader as gl  # noqa: E402

FIELDS = ["Id", "KeyFileId", "Page", "No", "Author", "Summary", "DateDocument", "FileIdMinio"]


def write_csv(rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8-sig", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in FIELDS})
    f.close()
    return f.name


class TestParse(unittest.TestCase):
    def setUp(self):
        self.path = write_csv([
            {"Id": "ABC-1", "KeyFileId": "KEY-1", "No": "10/QĐ", "FileIdMinio": "FILE-1",
             "Summary": "Quyết định cho sinh viên Nguyễn Minh Hoàng - 1241210011 rút môn học và nhận điểm W"},
            {"Id": "ABC-2", "No": "14/QĐ",
             "Summary": "Quyết định chuyển điểm cho sinh viên Võ Hoàng Duy - 1341219034, chuyển điểm các môn, mã số sinh viên mới 1531210014"},
            {"Id": "ABC-3", "No": "109/QĐ", "Summary": "Quyết định ban hành Quy chế quản lý và cấp phát văn bằng, chứng chỉ"},
            {"Id": "", "Summary": "bỏ qua dòng không có Id"},
        ])

    def tearDown(self):
        os.unlink(self.path)

    def test_rows_and_ids_lowercased(self):
        recs = gl.parse_rows(self.path)
        self.assertEqual([r["id"] for r in recs], ["abc-1", "abc-2", "abc-3"])
        self.assertEqual(recs[0]["key_file_id"], "key-1")
        self.assertEqual(recs[0]["file_id"], "file-1")

    def test_kind_and_person(self):
        a, b, c = gl.parse_rows(self.path)
        self.assertEqual((a["kind"], a["subtype"]), ("rut_mon_W", "WITHDRAW_COURSE_W"))
        self.assertEqual(a["person"]["name"], "Nguyễn Minh Hoàng")
        self.assertEqual(a["person"]["mssv"], "1241210011")
        self.assertEqual(a["person"]["person_id"], "person:1241210011")
        self.assertEqual((b["kind"], b["person"]["mssv_new"]), ("chuyen_diem", "1531210014"))
        self.assertEqual((c["kind"], c["person"]), ("khac", None))

    def test_person_key_no_diacritic_collision_when_mssv_present(self):
        self.assertNotEqual(gl.person_key("Lương Quân Vương", "1431110019"), gl.person_key("Lường Quân Vương", "1431110020"))

    def test_person_key_without_mssv_is_stable_and_diacritic_insensitive(self):
        self.assertEqual(gl.person_key("Lương Quân Vương", None), gl.person_key("luong quan vuong", None))

    def test_plan_counts_and_idempotent_cypher(self):
        plan = gl.build_plan(gl.parse_rows(self.path))
        self.assertEqual(len(plan), 3 + 3 + 2)                   # 3 Document + 3 Event + 2 Person
        for cypher, _ in plan:
            self.assertNotIn("DELETE", cypher.upper())
            self.assertNotIn("CREATE (", cypher)                  # chỉ MERGE, không CREATE node


if __name__ == "__main__":
    unittest.main()
