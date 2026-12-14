from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from services import app_demo


class AppDemoUnitTests(unittest.TestCase):
    def test_llm_artifacts_use_repository_model_cache(self) -> None:
        expected = (Path(app_demo.__file__).resolve().parents[1] / "models").resolve()
        self.assertEqual(app_demo.SETTINGS.llm_model_cache_dir, expected)

        spec = app_demo.MODEL_SPECS["vinai/PhoGPT-4B-Chat"]
        kwargs = app_demo._pretrained_kwargs(spec)
        self.assertEqual(Path(kwargs["cache_dir"]), expected)
        self.assertTrue(kwargs["trust_remote_code"])

    def test_collection_names_match_indexing_convention(self) -> None:
        self.assertEqual(
            app_demo.collection_name("fixed"),
            "rag__fixed__bge_m3__512__r001",
        )
        self.assertEqual(
            app_demo.collection_name("sahc"),
            "rag__sahc__bge_m3__dynamic__r001",
        )

    def test_all_models_have_a_distinct_prompt_adapter(self) -> None:
        strategies = {
            app_demo.build_prompt(model_id, "Câu hỏi?", "[E1] Bằng chứng").strategy
            for model_id in app_demo.MODEL_SPECS
        }
        self.assertEqual(len(strategies), len(app_demo.MODEL_SPECS))

    def test_context_reads_rag_payload_v1(self) -> None:
        hit = {
            "score": 0.91,
            "payload": {
                "document_id": "DOC-1",
                "document_no": "12/QĐ-EIU",
                "document_date": "2025-01-01",
                "document_summary": "Tóm tắt",
                "chunk_id": "CHUNK-1",
                "chunk_index": 2,
                "text": "Nội dung bằng chứng.",
                "page_start": 3,
                "page_end": 4,
                "file_name": "source.txt",
            },
        }

        context, evidences = app_demo.build_context([hit], max_chars=1_000)

        self.assertIn("[E1]", context)
        self.assertIn("Nội dung bằng chứng", context)
        self.assertEqual(evidences[0]["document_id"], "DOC-1")
        self.assertEqual(evidences[0]["page"], "3-4")

    def test_request_rejects_unknown_models(self) -> None:
        with self.assertRaisesRegex(ValueError, "Model không được hỗ trợ"):
            app_demo.AskRequest.parse(
                {
                    "question": "Câu hỏi",
                    "chunk_method": "fixed",
                    "model_id": "unknown/model",
                    "use_knowledge_graph": False,
                }
            )

    def test_public_config_has_one_default_model(self) -> None:
        defaults = app_demo.public_config()["defaults"]
        self.assertIn("model_id", defaults)
        self.assertNotIn("model_ids", defaults)

    def test_empty_retrieval_returns_one_answer_object(self) -> None:
        retrieval = app_demo.RetrievalResult(
            hits=(),
            collection="rag__fixed__bge_m3__512__r001",
            graph=app_demo.GraphDecision(route="DISABLED"),
            elapsed_ms=1.0,
            graph_ms=0.0,
            embedding_ms=0.5,
            embedding_cache_hit=True,
            qdrant_ms=0.5,
        )
        payload = {
            "question": "Câu hỏi",
            "chunk_method": "fixed",
            "model_id": "vinai/PhoGPT-4B-Chat",
            "use_knowledge_graph": False,
        }

        with patch.object(app_demo, "retrieve", return_value=retrieval):
            result = app_demo.answer_question(payload)

        self.assertIn("answer", result)
        self.assertNotIn("answers", result)
        self.assertEqual(result["answer"]["status"], "skipped")

    def test_retrieve_filters_on_document_id_when_graph_has_candidates(self) -> None:
        request = app_demo.AskRequest(
            question="Quyết định của Nguyễn Văn A",
            chunk_method="semantic",
            model_id="vinai/PhoGPT-4B-Chat",
            use_knowledge_graph=True,
            top_k=5,
            max_context_chars=8_000,
            max_new_tokens=256,
        )
        qdrant = Mock()
        qdrant.query_points.return_value = SimpleNamespace(points=[])
        graph = app_demo.GraphDecision(
            route="PERSON_EVENT",
            person="Nguyễn Văn A",
            event_type="DECISION",
            document_ids=("DOC-1",),
        )

        with (
            patch.object(app_demo.KG_RETRIEVER, "retrieve", return_value=graph),
            patch.object(
                app_demo,
                "embed_query",
                return_value=([0.1, 0.2], True, 0.01),
            ),
            patch.object(app_demo, "get_qdrant_client", return_value=qdrant),
        ):
            result = app_demo.retrieve(request)

        call = qdrant.query_points.call_args.kwargs
        condition = call["query_filter"].must[0]
        self.assertEqual(condition.key, "document_id")
        self.assertEqual(condition.match.any, ["DOC-1"])
        self.assertEqual(result.collection, "rag__semantic__bge_m3__dynamic__r001")
        self.assertTrue(result.embedding_cache_hit)

    def test_query_embedding_is_reused_when_only_chunk_method_changes(self) -> None:
        embedder = Mock()
        embedder.encode.return_value = SimpleNamespace(tolist=lambda: [0.1, 0.2])
        app_demo._QUERY_VECTOR_CACHE.clear()

        with patch.object(app_demo, "get_embedder", return_value=embedder):
            first_vector, first_hit, _ = app_demo.embed_query("Cùng một câu hỏi")
            second_vector, second_hit, _ = app_demo.embed_query("Cùng một câu hỏi")

        self.assertEqual(first_vector, second_vector)
        self.assertFalse(first_hit)
        self.assertTrue(second_hit)
        embedder.encode.assert_called_once()
        app_demo._QUERY_VECTOR_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
