"""SqliteKeywordRetriever / SqliteVectorRetriever のテスト"""

import json
import sqlite3
import struct
from pathlib import Path

import pytest
from quri_chat_core.infrastructure.performance_trace import (
    PerformanceTrace,
    collect_performance,
)

from src.infrastructure.index_builder import block_uuid, material_uuid
from src.infrastructure.index_db import (
    EmbeddingModel,
    IndexEmbeddingModelMismatchError,
    IndexNotFoundError,
    IndexSchemaMismatchError,
    connect_index,
    ensure_index_embedding_model,
)
from src.infrastructure.retrieval.sqlite_retriever import (
    NumpyMemoryVectorRetriever,
    SqliteKeywordRetriever,
    SqliteVectorRetriever,
)
from tests.conftest import FAKE_EMBEDDING_MODEL, NN_TEXT, FakeEmbedder


class TestSqliteKeywordRetriever:
    async def test_キーワード一致ブロックを完全なフィールドで返す(
        self, index_conn: sqlite3.Connection
    ) -> None:
        retriever = SqliteKeywordRetriever(index_conn)

        results = await retriever.search("パーセプトロン")

        assert len(results) >= 1
        block = results[0]
        expected_material_id = material_uuid("ml-basics", "nn", "nn.txt")
        assert block.material_id == expected_material_id
        assert block.block_id == block_uuid(expected_material_id, 1)
        assert "パーセプトロン" in block.content
        assert block.title == "NN 講義ノート"
        assert block.retrieval_source == "keyword"
        assert block.score == 1.0
        assert block.visible is True
        assert block.source_uri == "nn.txt"
        assert block.course_slug == "ml-basics"
        assert block.lecture_slug == "nn"
        assert block.page_number is None

    async def test_複数トークンは_OR_マッチしヒット数の多いブロックが先になる(
        self, index_conn: sqlite3.Connection
    ) -> None:
        retriever = SqliteKeywordRetriever(index_conn)

        results = await retriever.search("畳み込み 画像認識")

        assert len(results) >= 1
        top = results[0]
        # 両方のトークンを含む CNN ブロックが先頭に来る
        assert "畳み込み" in top.content
        assert "画像認識" in top.content
        assert top.lecture_slug == "cv"

    async def test_ダブルクォートのフレーズは語順を保持して一致する(
        self, index_conn: sqlite3.Connection
    ) -> None:
        retriever = SqliteKeywordRetriever(index_conn)

        match = await retriever.search('"gradient descent"')
        reversed_phrase = await retriever.search('"descent gradient"')

        assert len(match) >= 1
        assert "gradient descent" in match[0].content
        assert reversed_phrase == []

    async def test_コーススコープ外のブロックは返らずフォールバックもしない(
        self, index_conn: sqlite3.Connection
    ) -> None:
        retriever = SqliteKeywordRetriever(index_conn)

        results = await retriever.search("ニューラル", course_slug="stats")

        assert results == []

    async def test_講義スコープで教材が絞り込まれる(self, index_conn: sqlite3.Connection) -> None:
        retriever = SqliteKeywordRetriever(index_conn)

        results = await retriever.search("ニューラル", course_slug="ml-basics", lecture_slug="nn")

        assert len(results) >= 1
        assert all(b.lecture_slug == "nn" for b in results)

    async def test_ヒットゼロ件では空リストを返す(self, index_conn: sqlite3.Connection) -> None:
        retriever = SqliteKeywordRetriever(index_conn)

        assert await retriever.search("存在しないトピック九十九") == []

    async def test_空クエリでは空リストを返す(self, index_conn: sqlite3.Connection) -> None:
        retriever = SqliteKeywordRetriever(index_conn)

        assert await retriever.search("   ") == []

    async def test_非公開教材も検索結果には含まれ_visible_フラグで区別される(
        self, index_conn: sqlite3.Connection
    ) -> None:
        # 検索層では visible フィルタを行わない（出典表示の境界はエンジン側）。
        # matsuolab/quri の infra/CLAUDE.md "Chat RAG: visible Semantics" 参照。
        retriever = SqliteKeywordRetriever(index_conn)

        results = await retriever.search("シークレットキーワード")

        assert len(results) == 1
        assert results[0].visible is False


class TestSqliteVectorRetriever:
    @pytest.mark.parametrize("retriever_type", [SqliteVectorRetriever, NumpyMemoryVectorRetriever])
    async def test_parent_block_dedup_keeps_top_k_rank_and_first_source(
        self, index_conn: sqlite3.Connection, tmp_path, retriever_type
    ) -> None:
        writable = sqlite3.connect(tmp_path / "dedup-test.sqlite")
        writable.row_factory = sqlite3.Row
        index_conn.backup(writable)
        tied_vector = struct.pack("<32f", 1.0, *([0.0] * 31))
        writable.execute("UPDATE chunks SET embedding = ?", (tied_vector,))
        writable.commit()

        query = "同点スコアの順序とlecture scope"
        embedding = [1.0] + [0.0] * 31
        candidate_count = writable.execute(
            "SELECT COUNT(*) FROM chunks c "
            "JOIN blocks b ON b.id = c.block_id "
            "JOIN materials m ON m.id = b.material_id "
            "WHERE m.course_slug = 'ml-basics'"
        ).fetchone()[0]
        baseline = retriever_type(writable, FakeEmbedder(), top_k=100)
        deduplicated = retriever_type(
            writable, FakeEmbedder(), top_k=100, deduplicate_parent_blocks=True
        )

        original = baseline._search_sync(embedding, "ml-basics", None, query)
        result = deduplicated._search_sync(embedding, "ml-basics", None, query)

        expected = []
        seen = set()
        for block in original:
            if block.block_id not in seen:
                expected.append(block)
                seen.add(block.block_id)

        assert len(original) == candidate_count
        assert len({block.block_id for block in original}) > 1
        assert len({block.block_id for block in original}) < len(original)
        assert all(block.course_slug == "ml-basics" for block in original)
        assert len({block.score for block in original}) == 1
        assert [block.block_id for block in result] == [block.block_id for block in expected]
        assert [block.score for block in result] == [block.score for block in expected]
        assert [block.content for block in result] == [block.content for block in expected]
        assert [block.material_id for block in result] == [block.material_id for block in expected]
        assert [block.visible for block in result] == [block.visible for block in expected]
        assert [block.source_uri for block in result] == [block.source_uri for block in expected]
        assert [block.page_number for block in result] == [block.page_number for block in expected]
        assert [block.retrieval_source for block in result] == [
            block.retrieval_source for block in expected
        ]
        assert [block.lecture_slug for block in result] == [
            block.lecture_slug for block in expected
        ]

        lecture_baseline = retriever_type(writable, FakeEmbedder(), top_k=100)
        lecture_deduplicated = retriever_type(
            writable, FakeEmbedder(), top_k=100, deduplicate_parent_blocks=True
        )
        lecture_original = lecture_baseline._search_sync(embedding, "ml-basics", "nn", query)
        lecture_unique = lecture_deduplicated._search_sync(embedding, "ml-basics", "nn", query)
        lecture_expected = []
        lecture_seen = set()
        for block in lecture_original:
            if block.block_id not in lecture_seen:
                lecture_expected.append(block)
                lecture_seen.add(block.block_id)
        assert [block.block_id for block in lecture_unique] == [
            block.block_id for block in lecture_expected
        ]
        assert all(block.lecture_slug == "nn" for block in lecture_unique)

        trace = PerformanceTrace(model_name="test", question_chars=len(query))
        with collect_performance(trace):
            deduplicated._search_sync(embedding, "ml-basics", None, query)
        event = next(item for item in trace.events if item["kind"] == "retrieval")
        assert event["course_scope"] == "ml-basics"
        assert event["selected_chunk_count"] == candidate_count
        assert event["unique_parent_count"] == len({block.block_id for block in original})
        assert event["duplicate_parent_count"] == candidate_count - len(
            {block.block_id for block in original}
        )
        assert event["returned_block_count"] == len(result)
        assert event["deduplicated_parent_count"] == candidate_count - len(result)
        assert [hit["rank"] for hit in event["selected_hits"]] == list(
            range(1, candidate_count + 1)
        )
        expected_hits = []
        hit_blocks = set()
        for hit in event["selected_hits"]:
            if hit["block_id"] not in hit_blocks:
                expected_hits.append(hit)
                hit_blocks.add(hit["block_id"])
        assert event["hits"] == expected_hits
        assert all(
            hit["visible"] is block.visible
            for hit, block in zip(event["hits"], result, strict=True)
        )
        writable.close()

    async def test_計測はチャンクIDと親IDを記録し本文を記録しない(
        self, index_conn: sqlite3.Connection
    ) -> None:
        trace = PerformanceTrace(model_name="test", question_chars=8)
        retriever = SqliteVectorRetriever(index_conn, FakeEmbedder(), top_k=5)

        with collect_performance(trace):
            results = await retriever.search("パーセプトロン誤差逆伝播")

        event = next(item for item in trace.events if item["kind"] == "retrieval")
        assert event["retriever"] == "vector"
        assert event["candidate_chunk_count"] > 0
        assert len(event["hits"]) == len(results)
        assert all(isinstance(hit["chunk_id"], int) for hit in event["hits"])
        assert all(
            hit["block_id"] == str(result.block_id)
            for hit, result in zip(event["hits"], results, strict=True)
        )
        assert "NN_TEXT" not in json.dumps(event, ensure_ascii=False)
        assert all("content" not in hit for hit in event["hits"])

    async def test_類似ブロックがスコア降順で返る(self, index_conn: sqlite3.Connection) -> None:
        retriever = SqliteVectorRetriever(index_conn, FakeEmbedder(), top_k=3)

        # フェイク埋め込みはトライグラム重なりベースのため、教材文と十分に
        # 重なるクエリで「最も近いブロックが先頭に来る」ことを検証する
        results = await retriever.search("ベイズの定理は事前確率と尤度から事後確率を計算する")

        assert len(results) >= 1
        top = results[0]
        assert top.retrieval_source == "vector"
        assert "ベイズの定理" in top.content
        assert top.lecture_slug == "prob"
        scores = [b.score for b in results]
        assert scores == sorted(scores, reverse=True)

    async def test_チャンク一致がブロック全文に展開される(
        self, index_conn: sqlite3.Connection
    ) -> None:
        # NN_TEXT は 1 ブロック（512 トークン以内）だが、チャンク（150 トークン）には
        # 複数に分割される。返る content はチャンクではなくブロック全文であること。
        retriever = SqliteVectorRetriever(index_conn, FakeEmbedder(), top_k=5)

        results = await retriever.search("パーセプトロンと誤差逆伝播法")

        nn_material_id = material_uuid("ml-basics", "nn", "nn.txt")
        nn_blocks = [b for b in results if b.material_id == nn_material_id]
        assert len(nn_blocks) >= 1
        assert nn_blocks[0].content == NN_TEXT

        chunk_count = index_conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE block_id = ?",
            (str(nn_blocks[0].block_id),),
        ).fetchone()[0]
        assert chunk_count >= 2, "前提: ブロックは複数チャンクに分割されていること"

    async def test_スコープ外のチャンクは返らずフォールバックもしない(
        self, index_conn: sqlite3.Connection
    ) -> None:
        retriever = SqliteVectorRetriever(index_conn, FakeEmbedder(), top_k=3)

        results = await retriever.search(
            "ニューラルネットワーク", course_slug="stats", lecture_slug="prob"
        )

        assert all(b.course_slug == "stats" for b in results)

    async def test_top_k_で件数が制限される(self, index_conn: sqlite3.Connection) -> None:
        retriever = SqliteVectorRetriever(index_conn, FakeEmbedder(), top_k=2)

        results = await retriever.search("学習")

        assert len(results) <= 2


class TestConnectIndex:
    def test_索引ファイルが存在しない場合は作り方を案内するエラーになる(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "index.sqlite"

        with pytest.raises(IndexNotFoundError) as exc_info:
            connect_index(missing)

        assert str(missing) in str(exc_info.value)
        assert "build_index.py" in str(exc_info.value)

    def test_スキーマバージョン不一致の場合は作り直しを案内するエラーになる(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "index.sqlite"
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO index_meta VALUES ('schema_version', '0')")
        conn.commit()
        conn.close()

        with pytest.raises(IndexSchemaMismatchError) as exc_info:
            connect_index(path)

        assert "作り直して" in str(exc_info.value)

    def test_index_meta_を持たない_sqlite_ファイルも不一致エラーになる(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "index.sqlite"
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE other (id INTEGER)")
        conn.commit()
        conn.close()

        with pytest.raises(IndexSchemaMismatchError):
            connect_index(path)


class TestEnsureIndexEmbeddingModel:
    def test_索引と同じ埋め込みモデルなら通る(self, index_conn: sqlite3.Connection) -> None:
        ensure_index_embedding_model(index_conn, FAKE_EMBEDDING_MODEL)  # 例外なし

    def test_埋め込みモデルが違う場合は両方のモデル名と直し方を示すエラーになる(
        self, index_conn: sqlite3.Connection
    ) -> None:
        gemini = EmbeddingModel(name="gemini-embedding-001", dimensions=768)

        with pytest.raises(IndexEmbeddingModelMismatchError) as exc_info:
            ensure_index_embedding_model(index_conn, gemini)

        message = str(exc_info.value)
        assert "fake-trigram" in message
        assert "gemini-embedding-001" in message
        assert "LLM_PROVIDER" in message
        assert "build_index.py" in message

    def test_同じモデル名でも次元数が違えばエラーになる(
        self, index_conn: sqlite3.Connection
    ) -> None:
        other_dimensions = EmbeddingModel(
            name=FAKE_EMBEDDING_MODEL.name, dimensions=FAKE_EMBEDDING_MODEL.dimensions * 2
        )

        with pytest.raises(IndexEmbeddingModelMismatchError):
            ensure_index_embedding_model(index_conn, other_dimensions)
