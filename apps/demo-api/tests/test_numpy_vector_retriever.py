import sqlite3
import struct
from pathlib import Path

import pytest
from quri_chat_core.infrastructure.performance_trace import PerformanceTrace, collect_performance

from src.infrastructure.index_db import EmbeddingModel
from src.infrastructure.retrieval.sqlite_retriever import (
    NumpyMemoryVectorRetriever,
    SqliteVectorRetriever,
    _blob_to_embedding,
)


class FakeEmbedder:
    model = EmbeddingModel(name="fake-trigram", dimensions=32)

    async def embed(self, _text: str) -> list[float]:
        return [0.0] * self.model.dimensions


def test_numpy_and_sqlite_return_same_results_for_existing_vectors(
    index_conn: sqlite3.Connection,
) -> None:
    official = SqliteVectorRetriever(index_conn, FakeEmbedder(), top_k=5)
    numpy = NumpyMemoryVectorRetriever(index_conn, FakeEmbedder(), top_k=5)
    vectors = [
        _blob_to_embedding(row[0]).tolist()
        for row in index_conn.execute("SELECT embedding FROM chunks ORDER BY id").fetchall()
    ]

    for query in vectors:
        official_results = official._search_sync(query, None, None)
        numpy_results = numpy._search_sync(query, None, None)
        assert [item.block_id for item in numpy_results] == [
            item.block_id for item in official_results
        ]
        assert [item.score for item in numpy_results] == pytest.approx(
            [item.score for item in official_results], abs=1e-12
        )


def test_numpy_search_keeps_scope_top_k_visibility_and_parent_content(
    index_conn: sqlite3.Connection,
) -> None:
    retriever = NumpyMemoryVectorRetriever(index_conn, FakeEmbedder(), top_k=2)
    vector = _blob_to_embedding(
        index_conn.execute(
            "SELECT c.embedding FROM chunks c "
            "JOIN blocks b ON b.id = c.block_id "
            "JOIN materials m ON m.id = b.material_id "
            "WHERE m.course_slug = 'ml-basics' AND m.lecture_slug = 'nn' "
            "ORDER BY c.id LIMIT 1"
        ).fetchone()[0]
    ).tolist()
    results = retriever._search_sync(vector, "ml-basics", "nn")
    expected = SqliteVectorRetriever(index_conn, FakeEmbedder(), top_k=2)._search_sync(
        vector, "ml-basics", "nn"
    )

    assert len(results) <= 2
    assert [item.block_id for item in results] == [item.block_id for item in expected]
    assert all(item.course_slug == "ml-basics" for item in results)
    assert all(item.lecture_slug == "nn" for item in results)
    assert all(item.content for item in results)
    assert [item.visible for item in results] == [item.visible for item in expected]


def test_numpy_search_keeps_non_visible_material_flag(index_conn: sqlite3.Connection) -> None:
    row = index_conn.execute(
        "SELECT c.embedding FROM chunks c "
        "JOIN blocks b ON b.id = c.block_id "
        "JOIN materials m ON m.id = b.material_id "
        "WHERE m.visible = 0 LIMIT 1"
    ).fetchone()
    vector = _blob_to_embedding(row[0]).tolist()
    results = NumpyMemoryVectorRetriever(index_conn, FakeEmbedder(), top_k=5)._search_sync(
        vector, None, None
    )

    assert any(result.visible is False for result in results)


def test_numpy_zero_and_non_finite_query_vectors_are_handled(
    index_conn: sqlite3.Connection,
) -> None:
    retriever = NumpyMemoryVectorRetriever(index_conn, FakeEmbedder(), top_k=3)

    zero_results = retriever._search_sync([0.0] * retriever.dimensions, None, None)
    assert len(zero_results) == 3
    assert [item.score for item in zero_results] == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="有限"):
        retriever._search_sync([float("nan")] * retriever.dimensions, None, None)


def test_numpy_reload_picks_up_index_rows(index_conn: sqlite3.Connection, tmp_path: Path) -> None:
    writable = sqlite3.connect(tmp_path / "reload-copy.sqlite")
    writable.row_factory = sqlite3.Row
    index_conn.backup(writable)
    retriever = NumpyMemoryVectorRetriever(writable, FakeEmbedder(), top_k=5)
    initial_count = retriever.candidate_count
    row = writable.execute(
        "SELECT block_id, chunk_idx, chunk_text, embedding FROM chunks LIMIT 1"
    ).fetchone()
    writable.execute(
        "INSERT INTO chunks (block_id, chunk_idx, chunk_text, embedding) VALUES (?, ?, ?, ?)",
        (row[0], 999, row[2], row[3]),
    )
    writable.commit()

    retriever.reload()

    assert retriever.candidate_count == initial_count + 1
    writable.close()


def test_numpy_and_sqlite_keep_source_order_for_equal_scores(
    index_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    writable = sqlite3.connect(tmp_path / "tie-copy.sqlite")
    writable.row_factory = sqlite3.Row
    index_conn.backup(writable)
    vector_blob = struct.pack("<32f", 1.0, *([0.0] * 31))
    writable.execute("UPDATE chunks SET embedding = ?", (vector_blob,))
    writable.commit()
    expected_ids = [
        row[0] for row in writable.execute("SELECT id FROM chunks ORDER BY rowid LIMIT 5")
    ]
    numpy = NumpyMemoryVectorRetriever(writable, FakeEmbedder(), top_k=5)
    sqlite = SqliteVectorRetriever(writable, FakeEmbedder(), top_k=5)

    def hit_ids(retriever) -> list[int]:
        trace = PerformanceTrace(model_name="test", question_chars=0)
        with collect_performance(trace):
            retriever._search_sync([1.0] + [0.0] * 31, None, None)
        event = next(item for item in trace.events if item["kind"] == "retrieval")
        return [hit["chunk_id"] for hit in event["hits"]]

    assert hit_ids(sqlite) == expected_ids
    assert hit_ids(numpy) == expected_ids
    writable.close()


def test_numpy_reload_rejects_empty_index_vector_blob(
    index_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    writable = sqlite3.connect(tmp_path / "invalid-copy.sqlite")
    writable.row_factory = sqlite3.Row
    index_conn.backup(writable)
    retriever = NumpyMemoryVectorRetriever(writable, FakeEmbedder(), top_k=5)
    writable.execute("UPDATE chunks SET embedding = X'' WHERE id = (SELECT MIN(id) FROM chunks)")
    writable.commit()

    with pytest.raises(ValueError, match="BLOB"):
        retriever.reload()
    writable.close()
