import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from src.ingest import chunk_document, parse_markdown_file
from src.rag import (
    DEFAULT_MIN_SCORE,
    RAGPipeline,
    detect_query_language,
    is_conversational_meta,
)
from src.vector_store import VectorStore


class TestDatasetAndChunker(unittest.TestCase):
    def test_all_raw_markdown_files_parse_and_chunk(self) -> None:
        md_files = sorted(Path("data/raw").glob("*.md"))
        self.assertGreaterEqual(len(md_files), 8)

        seen_ids: set[str] = set()
        for path in md_files:
            meta, body = parse_markdown_file(path)
            for key in ("id", "title", "category", "language", "source", "last_updated"):
                self.assertIn(key, meta, f"Missing '{key}' in {path.name}")
            self.assertNotIn(meta["id"], seen_ids)
            seen_ids.add(meta["id"])

            chunks = chunk_document(meta, body)
            self.assertGreater(len(chunks), 0)
            for idx, chunk in enumerate(chunks):
                self.assertEqual(chunk["chunk_index"], idx)
                self.assertTrue(chunk["text"].startswith(f"Документ: {meta['title']}"))
                self.assertLessEqual(len(chunk["text"]), 1320)


class TestVectorStoreLocal(unittest.TestCase):
    def test_upsert_deduplication_and_category_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            with VectorStore(path=tmp_dir, collection_name="test_docs") as store:
                store.ensure_collection(vector_size=4)
                sample_chunks = [
                    {
                        "doc_id": "doc-services",
                        "title": "Услуги",
                        "category": "services",
                        "source": "https://balam-ai.kz/services",
                        "chunk_index": 0,
                        "text": "Томатис и ССУ",
                    },
                    {
                        "doc_id": "doc-contacts",
                        "title": "Контакты",
                        "category": "contacts",
                        "source": "https://balam-ai.kz/contacts",
                        "chunk_index": 0,
                        "text": "Астана, ул. Жанкент, 100",
                    },
                ]
                sample_vectors = [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ]

                store.upsert_chunks(sample_chunks, sample_vectors)
                # Upsert identical (doc_id, chunk_index) again to verify deterministic UUIDv5
                store.upsert_chunks(sample_chunks, sample_vectors)
                self.assertEqual(store.count(), 2)

                hits = store.search([1.0, 0.1, 0.0, 0.0], top_k=2)
                self.assertEqual(hits[0]["doc_id"], "doc-services")

                filtered = store.search(
                    [1.0, 0.1, 0.0, 0.0], top_k=2, category="contacts"
                )
                self.assertEqual(len(filtered), 1)
                self.assertEqual(filtered[0]["doc_id"], "doc-contacts")

                # Verify read-only snapshot works while primary VectorStore holds lock
                with VectorStore(
                    path=tmp_dir,
                    collection_name="test_docs",
                    allow_snapshot_if_locked=True,
                ) as ro_store:
                    self.assertEqual(ro_store.count(), 2)
                    ro_hits = ro_store.search([1.0, 0.0, 0.0, 0.0], top_k=1)
                    self.assertEqual(ro_hits[0]["doc_id"], "doc-services")


class TestRAGPipelineLogic(unittest.TestCase):
    def test_fallback_skips_llm_when_below_min_score(self) -> None:
        embedder = MagicMock()
        embedder.embed_text.return_value = [0.1, 0.2, 0.3]

        store = MagicMock()
        store.search.return_value = [
            {
                "score": 0.35,
                "text": "Случайный текст",
                "doc_id": "news",
                "title": "Новости",
                "category": "events",
                "source": "https://balam-ai.kz/news",
                "chunk_index": 0,
            }
        ]

        llm = MagicMock()
        rag = RAGPipeline(embedder=embedder, store=store, llm=llm)

        result = rag.answer(
            "Какая погода на Марсе?",
            min_score=DEFAULT_MIN_SCORE,
            enable_triage=False,
        )
        self.assertTrue(result["used_fallback"])
        llm.generate.assert_not_called()

    def test_grounded_generation_formats_chunks_and_history(self) -> None:
        embedder = MagicMock()
        embedder.embed_text.return_value = [0.9, 0.1, 0.0]

        store = MagicMock()
        store.search.return_value = [
            {
                "score": 0.76,
                "text": "Документ: Контакты\nТелефон: +7 (708) 917-75-13",
                "doc_id": "centers-and-contacts",
                "title": "Контакты фонда",
                "category": "contacts",
                "source": "https://balam-ai.kz/contacts",
                "chunk_index": 0,
            }
        ]

        llm = MagicMock()
        llm.generate.return_value = "Телефон Call-центра: +7 (708) 917-75-13 [1]."

        rag = RAGPipeline(embedder=embedder, store=store, llm=llm)
        history = [{"role": "user", "content": "Здравствуйте!"}]
        result = rag.answer("Подскажите телефон", chat_history=history)

        self.assertFalse(result["used_fallback"])
        self.assertIn("[1]", result["answer"])
        called_prompt = llm.generate.call_args.kwargs["prompt"]
        self.assertIn('<chunk id="1"', called_prompt)
        self.assertIn("Здравствуйте!", called_prompt)

    def test_multilingual_detection_and_query_translation(self) -> None:
        self.assertEqual(detect_query_language("Какие услуги есть в фонде?"), "ru")
        self.assertEqual(detect_query_language("Балам-ай орталығына қалай кіруге болады?"), "kk")
        self.assertEqual(detect_query_language("калай мен балам айга кире алам?"), "kk")
        self.assertEqual(detect_query_language("What services are available?"), "en")

        self.assertTrue(is_conversational_meta("привет"))
        self.assertTrue(is_conversational_meta("ты говоришь по казахски?"))
        self.assertFalse(is_conversational_meta("калай мен балам айга кире алам?"))

        embedder = MagicMock()
        embedder.embed_text.return_value = [0.5, 0.5, 0.0]
        store = MagicMock()
        store.search.return_value = [
            {
                "score": 0.84,
                "text": "Документ: Необходимые документы",
                "doc_id": "enrollment-and-documents",
                "title": "Как попасть",
                "category": "about",
                "source": "https://balam-ai.kz/about",
                "chunk_index": 0,
            }
        ]
        llm = MagicMock()
        llm.generate.side_effect = [
            '{"triage": "AUTO_ANSWER"}',
            "Как попасть в центр фонда Балам-ай?",
            "Орталыққа түсу үшін медициналық карта және ХҚКО өтініші қажет [1].",
        ]

        rag = RAGPipeline(embedder=embedder, store=store, llm=llm)
        res = rag.answer("калай мен балам айга кире алам?")

        self.assertEqual(res["triage"], "AUTO_ANSWER")
        self.assertEqual(res["rewritten_query"], "Как попасть в центр фонда Балам-ай?")
        embedder.embed_text.assert_called_once_with("Как попасть в центр фонда Балам-ай?")
        self.assertIn("[1]", res["answer"])


if __name__ == "__main__":
    unittest.main()
