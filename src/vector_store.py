import logging
import math
import re
import shutil
import tempfile
import uuid
from collections import Counter
from pathlib import Path
from typing import Any
from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "qdrant_db"
DEFAULT_COLLECTION = "balam_ai_docs"
TOKEN_RE = re.compile(r"[a-zа-яёәіңғүұқөһ0-9]+", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if len(tok) > 1]


class VectorStore:
    """Local persistent Qdrant vector store with optional BM25+Dense RRF Hybrid Search."""

    def __init__(
        self,
        path: str = DEFAULT_DB_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        allow_snapshot_if_locked: bool = False,
    ) -> None:
        self.path = path
        self.collection_name = collection_name
        self._temp_snapshot_dir: tempfile.TemporaryDirectory[str] | None = None
        self._bm25_corpus: list[dict[str, Any]] | None = None
        self._bm25_doc_freqs: Counter[str] = Counter()
        self._bm25_avg_len: float = 0.0

        try:
            self.client = QdrantClient(path=self.path)
            logger.info(
                "Initialized local QdrantClient at '%s' (collection='%s')",
                self.path,
                self.collection_name,
            )
        except RuntimeError as exc:
            if "already accessed by another instance" not in str(exc):
                raise

            if not allow_snapshot_if_locked or not Path(self.path).exists():
                raise RuntimeError(
                    f"Локальная база Qdrant '{self.path}' сейчас открыта другим процессом "
                    f"(например, запущенным Streamlit-приложением). Остановите Streamlit (Ctrl+C) "
                    f"перед запуском записи/индексации."
                ) from exc

            self._temp_snapshot_dir = tempfile.TemporaryDirectory(prefix="qdrant_ro_")
            snapshot_path = Path(self._temp_snapshot_dir.name) / "qdrant_db"
            shutil.copytree(
                self.path,
                snapshot_path,
                ignore=shutil.ignore_patterns(".lock"),
            )
            self.client = QdrantClient(path=str(snapshot_path))
            logger.info(
                "Primary '%s' is open in another process (e.g. Streamlit); "
                "using isolated read-only snapshot at '%s'.",
                self.path,
                snapshot_path,
            )

    def ensure_collection(
        self, vector_size: int, recreate: bool = False
    ) -> None:
        """Create the Qdrant collection if missing, or recreate it if requested."""
        exists = self.client.collection_exists(self.collection_name)

        if exists and recreate:
            logger.info(
                "Deleting existing collection '%s' (recreate=True)...",
                self.collection_name,
            )
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            logger.info(
                "Created collection '%s' (vector_size=%d, metric=COSINE)",
                self.collection_name,
                vector_size,
            )
        else:
            logger.info(
                "Collection '%s' already exists (reusing).",
                self.collection_name,
            )
        self._bm25_corpus = None

    @staticmethod
    def make_point_id(doc_id: str, chunk_index: int) -> str:
        """Deterministic UUIDv5 from (doc_id, chunk_index) to prevent duplicates."""
        key = f"{doc_id}::{chunk_index}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, key))

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
    ) -> int:
        """Upsert document chunks and their embedding vectors into Qdrant."""
        if self._temp_snapshot_dir is not None:
            raise RuntimeError(
                "Cannot upsert chunks into a read-only snapshot while primary DB is locked."
            )
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Mismatch between chunks ({len(chunks)}) and vectors ({len(vectors)})."
            )
        if not chunks:
            return 0

        points: list[models.PointStruct] = []
        for chunk, vector in zip(chunks, vectors):
            doc_id = str(chunk["doc_id"])
            chunk_index = int(chunk["chunk_index"])
            point_id = self.make_point_id(doc_id, chunk_index)

            payload = {
                "text": chunk["text"],
                "doc_id": doc_id,
                "title": chunk.get("title", ""),
                "category": chunk.get("category", "other"),
                "source": chunk.get("source", ""),
                "chunk_index": chunk_index,
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        self._bm25_corpus = None
        logger.info(
            "Upserted %d points into collection '%s'.",
            len(points),
            self.collection_name,
        )
        return len(points)

    def _ensure_bm25_index(self) -> None:
        if self._bm25_corpus is not None:
            return
        if not self.client.collection_exists(self.collection_name):
            self._bm25_corpus = []
            return

        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=1000,
            with_payload=True,
            with_vectors=False,
        )
        corpus: list[dict[str, Any]] = []
        doc_freqs: Counter[str] = Counter()
        total_len = 0

        for pt in points:
            payload = pt.payload or {}
            text = str(payload.get("text", ""))
            tokens = _tokenize(text)
            tf = Counter(tokens)
            total_len += len(tokens)
            for term in tf:
                doc_freqs[term] += 1
            corpus.append(
                {
                    "key": (payload.get("doc_id", ""), int(payload.get("chunk_index", 0))),
                    "payload": payload,
                    "tokens_len": len(tokens),
                    "tf": tf,
                }
            )

        self._bm25_corpus = corpus
        self._bm25_doc_freqs = doc_freqs
        self._bm25_avg_len = (total_len / len(corpus)) if corpus else 1.0

    def _bm25_search(
        self,
        query_text: str,
        top_k: int = 10,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        self._ensure_bm25_index()
        if not self._bm25_corpus:
            return []

        q_tokens = _tokenize(query_text)
        if not q_tokens:
            return []

        n_docs = len(self._bm25_corpus)
        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, dict[str, Any]]] = []

        for item in self._bm25_corpus:
            payload = item["payload"]
            if category and payload.get("category") != category:
                continue

            doc_len = item["tokens_len"] or 1
            tf: Counter[str] = item["tf"]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._bm25_doc_freqs.get(term, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * (doc_len / self._bm25_avg_len))
                score += idf * ((freq * (k1 + 1.0)) / denom)

            if score > 0:
                scored.append((score, payload))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[dict[str, Any]] = []
        for bm25_score, payload in scored[:top_k]:
            results.append(
                {
                    "bm25_score": float(bm25_score),
                    "text": payload.get("text", ""),
                    "doc_id": payload.get("doc_id", ""),
                    "title": payload.get("title", ""),
                    "category": payload.get("category", ""),
                    "source": payload.get("source", ""),
                    "chunk_index": payload.get("chunk_index", 0),
                }
            )
        return results

    def search(
        self,
        query_vector: list[float],
        top_k: int = 4,
        category: str | None = None,
        query_text: str | None = None,
        hybrid: bool = False,
    ) -> list[dict[str, Any]]:
        """Search Qdrant using dense cosine similarity, optionally fused with BM25 via RRF."""
        query_filter = (
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="category",
                        match=models.MatchValue(value=category),
                    )
                ]
            )
            if category
            else None
        )

        fetch_k = max(top_k * 3, 12) if (hybrid and query_text) else top_k
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=fetch_k,
            with_payload=True,
        )

        dense_results: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            dense_results.append(
                {
                    "score": float(point.score),
                    "text": payload.get("text", ""),
                    "doc_id": payload.get("doc_id", ""),
                    "title": payload.get("title", ""),
                    "category": payload.get("category", ""),
                    "source": payload.get("source", ""),
                    "chunk_index": payload.get("chunk_index", 0),
                }
            )

        if not hybrid or not query_text:
            return dense_results[:top_k]

        bm25_results = self._bm25_search(query_text, top_k=fetch_k, category=category)
        if not bm25_results:
            return dense_results[:top_k]

        # Reciprocal Rank Fusion (RRF) combining Dense + BM25 rankings
        rrf_k = 60.0
        fused: dict[tuple[str, int], dict[str, Any]] = {}

        for rank, item in enumerate(dense_results, start=1):
            key = (item["doc_id"], int(item["chunk_index"]))
            entry = fused.setdefault(key, {**item, "rrf": 0.0, "bm25_rank": None})
            entry["rrf"] += 1.0 / (rrf_k + rank)

        for rank, item in enumerate(bm25_results, start=1):
            key = (item["doc_id"], int(item["chunk_index"]))
            if key not in fused:
                # Chunks found only by BM25 get a baseline semantic score proxy
                fused[key] = {
                    **item,
                    "score": 0.48,
                    "rrf": 0.0,
                    "bm25_rank": rank,
                }
            else:
                fused[key]["bm25_rank"] = rank
            fused[key]["rrf"] += 1.0 / (rrf_k + rank)

        ranked = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)
        return ranked[:top_k]

    def count(self) -> int:
        """Return exact number of points stored in the collection."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(
            self.client.count(
                collection_name=self.collection_name,
                exact=True,
            ).count
        )

    def close(self) -> None:
        """Close underlying local Qdrant storage cleanly and remove any temp snapshot."""
        self.client.close()
        if self._temp_snapshot_dir is not None:
            self._temp_snapshot_dir.cleanup()
            self._temp_snapshot_dir = None

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
