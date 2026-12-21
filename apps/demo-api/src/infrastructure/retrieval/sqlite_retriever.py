"""index.sqlite に対するローカル検索（Retriever 実装）

matsuolab/quri の検索ツールの挙動仕様を sqlite で再現する:

- keyword 検索: `PostgresKeywordSearchTool` の ILIKE 検索を LIKE で再現。
  トークン OR マッチ + ヒット数降順、score は 1.0 固定。
- vector 検索: `S3VectorsMaterialSearchTool` を総当たりコサイン類似度で再現。
  チャンク一致をブロック全文に展開する（Small-to-Big）。
- visible フィルタは検索層では行わない（出典表示の境界はエンジン側。
  matsuolab/quri の infra/CLAUDE.md "Chat RAG: visible Semantics" 参照）。
- scope ヒット 0 件でも scope なしで再検索しない（認可境界を越えた漏洩を防ぐポリシー）。
"""

import asyncio
import hashlib
import logging
import shlex
import sqlite3
import threading
import time
from array import array
from itertools import chain
from typing import Any
from uuid import UUID

import numpy as np
from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.infrastructure.performance_trace import (
    performance_trace_active,
    record_performance_event,
)

from src.infrastructure.embeddings import Embedder

logger = logging.getLogger(__name__)

_MAX_WORDS = 8


def _query_digest(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]


def _retrieval_hits(
    results: list[RetrievedBlock],
    chunk_ids: list[int | None],
    ranks: list[int] | None = None,
) -> list[dict[str, Any]]:
    hit_ranks = ranks if ranks is not None else list(range(1, len(results) + 1))
    return [
        {
            "rank": rank,
            "chunk_id": chunk_id,
            "block_id": str(block.block_id),
            "material_id": str(block.material_id),
            "score": block.score,
            "content_chars": len(block.content),
            "visible": block.visible,
        }
        for rank, block, chunk_id in zip(hit_ranks, results, chunk_ids, strict=True)
    ]


def _retrieval_row_hits(
    selected: list[tuple[float, sqlite3.Row]], chunk_ids: list[int]
) -> list[dict[str, Any]]:
    return [
        {
            "rank": rank,
            "chunk_id": chunk_id,
            "block_id": str(row["block_id"]),
            "material_id": str(row["material_id"]),
            "score": score,
            "content_chars": len(row["content"]),
            "visible": bool(row["visible"]),
        }
        for rank, ((score, row), chunk_id) in enumerate(
            zip(selected, chunk_ids, strict=True), start=1
        )
    ]


def _unique_parent_positions(block_ids: list[str]) -> list[int]:
    """Return first-occurrence positions, preserving retrieval rank."""
    seen: set[str] = set()
    positions: list[int] = []
    for position, block_id in enumerate(block_ids):
        if block_id not in seen:
            seen.add(block_id)
            positions.append(position)
    return positions


def _tokenize(query: str) -> list[str]:
    """クエリ文字列をトークンに分解する（matsuolab/quri の keyword_search_tool と同一）。

    ダブルクォートで囲まれた部分はフレーズとして保持する。
    不正なクォートの場合は素朴な空白分割にフォールバックする。
    """
    lex = shlex.shlex(query, posix=True)
    lex.quotes = '"'
    lex.escape = ""
    lex.whitespace_split = True
    try:
        raw = list(lex)
    except ValueError:
        raw = query.split()
    return list(dict.fromkeys(t for t in raw if t))[:_MAX_WORDS]


def _escape_like(token: str) -> str:
    """LIKE 検索用に特殊文字をエスケープする（ESCAPE '\\' と組み合わせて使用）"""
    token = token.replace("\\", "\\\\")
    token = token.replace("%", "\\%")
    token = token.replace("_", "\\_")
    return token


def _embedding_to_blob(embedding: list[float]) -> bytes:
    """埋め込みベクトルを float32 リトルエンディアン BLOB に変換する"""
    return array("f", embedding).tobytes()


def _blob_to_embedding(blob: bytes) -> array:
    """BLOB を float32 配列に復元する"""
    a = array("f")
    a.frombytes(blob)
    return a


def _cosine_similarity(query: list[float], target: array) -> float:
    """コサイン類似度。OpenAI 埋め込みは単位ベクトルだが、次元数を減らした Gemini 埋め込みや
    フェイク埋め込みは単位ベクトルではないため、正規化込みで計算する。"""
    dot = 0.0
    q_norm = 0.0
    t_norm = 0.0
    for q, t in zip(query, target, strict=True):
        dot += q * t
        q_norm += q * q
        t_norm += t * t
    if q_norm == 0.0 or t_norm == 0.0:
        return 0.0
    return dot / ((q_norm**0.5) * (t_norm**0.5))


_BLOCK_COLUMNS = """
    b.id            AS block_id,
    b.content       AS content,
    b.page_number   AS page_number,
    m.id            AS material_id,
    m.title         AS title,
    m.visible       AS visible,
    m.file_name     AS file_name,
    m.course_slug   AS course_slug,
    m.lecture_slug  AS lecture_slug
"""


def _row_to_block(
    row: sqlite3.Row, *, retrieval_source: str, score: float, content: str | None = None
) -> RetrievedBlock:
    return RetrievedBlock(
        block_id=UUID(row["block_id"]),
        content=content if content is not None else row["content"],
        retrieval_source=retrieval_source,  # type: ignore[arg-type]
        title=row["title"],
        material_id=UUID(row["material_id"]),
        visible=bool(row["visible"]),
        source_uri=row["file_name"],
        score=score,
        page_number=row["page_number"],
        course_slug=row["course_slug"],
        lecture_slug=row["lecture_slug"],
    )


class SqliteKeywordRetriever:
    """LIKE による教材キーワード検索（matsuolab/quri の PostgresKeywordSearchTool 互換）"""

    def __init__(self, conn: sqlite3.Connection, *, top_k: int = 5):
        self._conn = conn
        self._top_k = top_k

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        return await asyncio.to_thread(self._search_sync, query, course_slug, lecture_slug)

    def _search_sync(
        self,
        query: str,
        course_slug: str | None,
        lecture_slug: str | None,
    ) -> list[RetrievedBlock]:
        words = _tokenize(query)
        if not words:
            logger.info("キーワード検索完了: query=%r, 件数=%d", query, 0)
            return []

        params: list[Any] = []
        like_clauses: list[str] = []
        for word in words:
            like_clauses.append("b.content LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(word)}%")

        where_like = (
            like_clauses[0] if len(like_clauses) == 1 else "(" + " OR ".join(like_clauses) + ")"
        )
        hit_count_expr = " + ".join(
            f"CASE WHEN {clause} THEN 1 ELSE 0 END" for clause in like_clauses
        )
        # hit_count_expr 内のプレースホルダにも同じ値を渡す
        params = params + params

        sql = f"""
            SELECT {_BLOCK_COLUMNS}, ({hit_count_expr}) AS hit_count
            FROM blocks b
            INNER JOIN materials m ON m.id = b.material_id
            WHERE {where_like}
        """

        if course_slug:
            sql += " AND m.course_slug = ?"
            params.append(course_slug)
        if lecture_slug:
            sql += " AND m.lecture_slug = ?"
            params.append(lecture_slug)

        sql += " ORDER BY hit_count DESC, b.rowid DESC LIMIT ?"
        params.append(self._top_k)

        measured = performance_trace_active()
        sqlite_started = time.perf_counter() if measured else None
        rows = self._conn.execute(sql, params).fetchall()
        sqlite_elapsed = time.perf_counter() - sqlite_started if sqlite_started else 0.0
        expand_started = time.perf_counter() if measured else None
        results = [_row_to_block(row, retrieval_source="keyword", score=1.0) for row in rows]
        if measured and expand_started is not None:
            expand_elapsed = time.perf_counter() - expand_started
            record_performance_event(
                {
                    "kind": "retrieval",
                    "retriever": "keyword",
                    "query_sha256_16": _query_digest(query),
                    "query_chars": len(query),
                    "top_k": self._top_k,
                    "course_scope": course_slug,
                    "lecture_scope": lecture_slug,
                    "sqlite_search_s": round(sqlite_elapsed, 6),
                    "block_materialization_s": round(expand_elapsed, 6),
                    "hits": _retrieval_hits(results, [None] * len(results)),
                }
            )
        logger.info("キーワード検索完了: query=%r, 件数=%d", query, len(results))
        return results


class SqliteVectorRetriever:
    """総当たりコサイン類似度による教材ベクトル検索

    （matsuolab/quri の S3VectorsMaterialSearchTool 互換、Small-to-Big 込み）
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: Embedder,
        *,
        top_k: int = 5,
        deduplicate_parent_blocks: bool = False,
    ):
        self._conn = conn
        self._embedder = embedder
        self._top_k = top_k
        self._deduplicate_parent_blocks = deduplicate_parent_blocks

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        logger.info(
            "RAG 検索開始: query=%r, course=%s, lecture=%s, top_k=%d",
            query,
            course_slug,
            lecture_slug,
            self._top_k,
        )
        embedding = await self._embedder.embed(query)
        results = await asyncio.to_thread(
            self._search_sync, embedding, course_slug, lecture_slug, query
        )
        logger.info("RAG 検索完了: returned=%d", len(results))
        return results

    def _search_sync(
        self,
        embedding: list[float],
        course_slug: str | None,
        lecture_slug: str | None,
        query: str = "",
    ) -> list[RetrievedBlock]:
        params: list[Any] = []
        measured = performance_trace_active()
        chunk_id_column = ", c.id AS chunk_id" if measured else ""
        sql = f"""
            SELECT {_BLOCK_COLUMNS}{chunk_id_column}, c.chunk_text AS chunk_text, c.embedding AS embedding
            FROM chunks c
            INNER JOIN blocks b ON b.id = c.block_id
            INNER JOIN materials m ON m.id = b.material_id
            WHERE 1 = 1
        """
        # scope ヒット 0 件で scope-less に再検索すると認可境界を越えた漏洩を起こすため、
        # ここでは fallback せず空結果のままにする。
        if course_slug:
            sql += " AND m.course_slug = ?"
            params.append(course_slug)
        if lecture_slug:
            sql += " AND m.lecture_slug = ?"
            params.append(lecture_slug)

        sqlite_started = time.perf_counter() if measured else None
        rows = self._conn.execute(sql, params).fetchall()
        sqlite_elapsed = time.perf_counter() - sqlite_started if sqlite_started else 0.0
        score_started = time.perf_counter() if measured else None
        scored: list[tuple[float, sqlite3.Row]] = []
        for row in rows:
            score = _cosine_similarity(embedding, _blob_to_embedding(row["embedding"]))
            scored.append((score, row))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        score_elapsed = time.perf_counter() - score_started if score_started else 0.0

        # Small-to-Big: チャンク一致をブロック全文（blocks.content）に展開して返す
        expansion_started = time.perf_counter() if measured else None
        selected = scored[: self._top_k]
        selected_chunk_ids = [int(row["chunk_id"]) for _, row in selected] if measured else []
        if self._deduplicate_parent_blocks:
            positions = _unique_parent_positions([str(row["block_id"]) for _, row in selected])
            returned = [selected[position] for position in positions]
            returned_chunk_ids = (
                [selected_chunk_ids[position] for position in positions] if measured else []
            )
        else:
            returned = selected
            returned_chunk_ids = selected_chunk_ids
        results = [
            _row_to_block(row, retrieval_source="vector", score=score) for score, row in returned
        ]
        if measured and expansion_started is not None:
            expansion_elapsed = time.perf_counter() - expansion_started
            record_performance_event(
                {
                    "kind": "retrieval",
                    "retriever": "vector",
                    "query_sha256_16": _query_digest(query),
                    "query_chars": len(query),
                    "top_k": self._top_k,
                    "course_scope": course_slug,
                    "lecture_scope": lecture_slug,
                    "sqlite_fetch_s": round(sqlite_elapsed, 6),
                    "cosine_and_sort_s": round(score_elapsed, 6),
                    "parent_block_expansion_s": round(expansion_elapsed, 6),
                    "candidate_chunk_count": len(rows),
                    "selected_chunk_count": len(selected),
                    "unique_parent_count": len({str(row["block_id"]) for _, row in selected}),
                    "duplicate_parent_count": len(selected)
                    - len({str(row["block_id"]) for _, row in selected}),
                    "returned_block_count": len(results),
                    "deduplicated_parent_count": len(selected) - len(results),
                    "hits": _retrieval_hits(
                        results,
                        returned_chunk_ids,
                        [position + 1 for position in positions]
                        if self._deduplicate_parent_blocks
                        else None,
                    ),
                    "selected_hits": _retrieval_row_hits(selected, selected_chunk_ids),
                }
            )
        return results


class NumpyMemoryVectorRetriever:
    """索引ベクトルをfloat64配列で保持する完全cosine検索。"""

    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: Embedder,
        *,
        top_k: int = 5,
        deduplicate_parent_blocks: bool = False,
    ):
        self._conn = conn
        self._embedder = embedder
        self._top_k = top_k
        self._deduplicate_parent_blocks = deduplicate_parent_blocks
        self._lock = threading.RLock()
        self._normalized_embeddings = np.empty((0, 0), dtype=np.float64)
        self._chunk_ids: list[int] = []
        self._block_ids: list[str] = []
        self._blocks: dict[str, sqlite3.Row] = {}
        self._course_slugs: list[str] = []
        self._lecture_slugs: list[str] = []
        self._dimensions = 0
        self.reload()

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def candidate_count(self) -> int:
        return len(self._chunk_ids)

    def reload(self) -> None:
        """SQLite索引を再読込する。索引を差し替えた後はDB接続も更新して呼ぶ。"""
        started = time.perf_counter()
        with self._lock:
            block_rows = self._conn.execute(
                f"SELECT {_BLOCK_COLUMNS} FROM blocks b "
                "INNER JOIN materials m ON m.id = b.material_id"
            ).fetchall()
            blocks = {str(row["block_id"]): row for row in block_rows}
            cursor = self._conn.execute("SELECT id, block_id, embedding FROM chunks ORDER BY rowid")
            first = cursor.fetchone()
            if first is None:
                self._normalized_embeddings = np.empty((0, 0), dtype=np.float64)
                self._chunk_ids = []
                self._block_ids = []
                self._blocks = blocks
                self._course_slugs = []
                self._lecture_slugs = []
                self._dimensions = 0
                return

            first_blob = first["embedding"]
            if not first_blob or len(first_blob) % 4 != 0:
                raise ValueError(f"索引ベクトルBLOBが空または不正です: chunk_id={first['id']}")
            first_vector = np.frombuffer(first_blob, dtype="<f4")
            dimensions = int(first_vector.size)
            count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            matrix = np.empty((count, dimensions), dtype=np.float64)
            chunk_ids: list[int] = []
            block_ids: list[str] = []
            course_slugs: list[str] = []
            lecture_slugs: list[str] = []
            for index, row in enumerate(chain((first,), cursor)):
                blob = row["embedding"]
                if not blob or len(blob) % 4 != 0:
                    raise ValueError(f"索引ベクトルBLOBが空または不正です: chunk_id={row['id']}")
                vector = np.frombuffer(blob, dtype="<f4")
                if vector.size != dimensions:
                    raise ValueError(
                        f"索引ベクトルの次元が一致しません: expected={dimensions}, actual={vector.size}"
                    )
                if not np.isfinite(vector).all():
                    raise ValueError(f"索引ベクトルに有限でない値があります: chunk_id={row['id']}")
                block_id = str(row["block_id"])
                block = blocks.get(block_id)
                if block is None:
                    raise ValueError(f"索引chunkの親blockがありません: chunk_id={row['id']}")
                matrix[index] = vector
                chunk_ids.append(int(row["id"]))
                block_ids.append(block_id)
                course_slugs.append(block["course_slug"])
                lecture_slugs.append(block["lecture_slug"])

            norms = np.linalg.norm(matrix, axis=1)
            nonzero = norms > 0.0
            matrix[nonzero] /= norms[nonzero, None]
            matrix[~nonzero] = 0.0
            self._normalized_embeddings = matrix
            self._chunk_ids = chunk_ids
            self._block_ids = block_ids
            self._blocks = blocks
            self._course_slugs = course_slugs
            self._lecture_slugs = lecture_slugs
            self._dimensions = dimensions
        logger.info(
            "NumPyベクトル索引を読み込みました: candidates=%d, dimensions=%d, elapsed=%.3fs",
            self.candidate_count,
            self.dimensions,
            time.perf_counter() - started,
        )

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        embedding = await self._embedder.embed(query)
        return await asyncio.to_thread(
            self._search_sync, embedding, course_slug, lecture_slug, query
        )

    def _search_sync(
        self,
        embedding: list[float],
        course_slug: str | None,
        lecture_slug: str | None,
        query: str = "",
    ) -> list[RetrievedBlock]:
        query_vector = np.asarray(embedding, dtype=np.float64)
        if query_vector.ndim != 1 or query_vector.size != self._dimensions:
            raise ValueError(
                f"質問ベクトルの次元が索引と一致しません: "
                f"expected={self._dimensions}, actual={query_vector.size}"
            )
        if not np.isfinite(query_vector).all():
            raise ValueError("質問ベクトルには有限の値が必要です")

        measured = performance_trace_active()
        score_started = time.perf_counter() if measured else None
        query_norm = float(np.linalg.norm(query_vector))
        with self._lock:
            mask = np.ones(self.candidate_count, dtype=bool)
            if course_slug:
                mask &= np.fromiter(
                    (slug == course_slug for slug in self._course_slugs),
                    dtype=bool,
                    count=self.candidate_count,
                )
            if lecture_slug:
                mask &= np.fromiter(
                    (slug == lecture_slug for slug in self._lecture_slugs),
                    dtype=bool,
                    count=self.candidate_count,
                )
            candidate_indices = np.flatnonzero(mask)
            if candidate_indices.size == 0:
                return []
            if query_norm == 0.0:
                scores = np.zeros(candidate_indices.size, dtype=np.float64)
            else:
                normalized_query = query_vector / query_norm
                scores = (
                    self._normalized_embeddings @ normalized_query
                    if candidate_indices.size == self.candidate_count
                    else self._normalized_embeddings[candidate_indices] @ normalized_query
                )
            order = np.argsort(-scores, kind="stable")[: self._top_k]
            selected_indices = candidate_indices[order]
            selected_scores = scores[order]
        score_elapsed = time.perf_counter() - score_started if score_started else 0.0
        selected_chunk_ids = [self._chunk_ids[int(index)] for index in selected_indices]
        selected_block_ids = [self._block_ids[int(index)] for index in selected_indices]
        if self._deduplicate_parent_blocks:
            positions = _unique_parent_positions(selected_block_ids)
            returned_indices = selected_indices[positions]
            returned_scores = selected_scores[positions]
            returned_chunk_ids = [selected_chunk_ids[position] for position in positions]
        else:
            returned_indices = selected_indices
            returned_scores = selected_scores
            returned_chunk_ids = selected_chunk_ids
        expansion_started = time.perf_counter() if measured else None
        results = [
            _row_to_block(
                self._blocks[self._block_ids[int(index)]],
                retrieval_source="vector",
                score=float(score),
            )
            for index, score in zip(returned_indices, returned_scores, strict=True)
        ]
        expansion_elapsed = (
            time.perf_counter() - expansion_started if expansion_started is not None else 0.0
        )
        if measured:
            record_performance_event(
                {
                    "kind": "retrieval",
                    "retriever": "vector_numpy",
                    "query_sha256_16": _query_digest(query),
                    "query_chars": len(query),
                    "top_k": self._top_k,
                    "course_scope": course_slug,
                    "lecture_scope": lecture_slug,
                    "sqlite_fetch_s": 0.0,
                    "cosine_and_sort_s": round(score_elapsed, 6),
                    "parent_block_expansion_s": round(expansion_elapsed, 6),
                    "candidate_chunk_count": int(candidate_indices.size),
                    "selected_chunk_count": len(selected_indices),
                    "unique_parent_count": len(set(selected_block_ids)),
                    "duplicate_parent_count": len(selected_block_ids)
                    - len(set(selected_block_ids)),
                    "returned_block_count": len(results),
                    "deduplicated_parent_count": len(selected_indices) - len(results),
                    "hits": _retrieval_hits(
                        results,
                        returned_chunk_ids,
                        [int(position) + 1 for position in positions]
                        if self._deduplicate_parent_blocks
                        else None,
                    ),
                    "selected_hits": [
                        {
                            "rank": rank,
                            "chunk_id": chunk_id,
                            "block_id": block_id,
                            "material_id": str(self._blocks[block_id]["material_id"]),
                            "score": float(score),
                            "content_chars": len(self._blocks[block_id]["content"]),
                            "visible": bool(self._blocks[block_id]["visible"]),
                        }
                        for rank, (block_id, chunk_id, score) in enumerate(
                            zip(
                                selected_block_ids,
                                selected_chunk_ids,
                                selected_scores,
                                strict=True,
                            ),
                            start=1,
                        )
                    ],
                }
            )
        return results
