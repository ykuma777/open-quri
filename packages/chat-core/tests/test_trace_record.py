"""回答までの流れの記録（TraceRecord）のテスト

エンジンが 1 回の質問を答え終えたときに trace_sink へ渡す記録を確かめる。
"""

import hashlib
import json
from collections.abc import Sequence
from uuid import UUID

from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel

from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.infrastructure.agent_factory import DEFAULT_USAGE_LIMITS
from quri_chat_core.infrastructure.agent_run_state import RejectedBlockId
from quri_chat_core.infrastructure.pydantic_ai_engine import PydanticAIChatEngine
from quri_chat_core.infrastructure.trace_record import (
    DeclaredAnswerBasis,
    TraceCitation,
    TraceRecord,
    TraceToolCall,
    TraceToolResult,
)
from quri_chat_core.retriever import RetrievalToolName, build_retrieval_tool_factory
from tests.conftest import make_scripted_chat_model

VISIBLE_ID = UUID("22222222-2222-2222-2222-222222222222")
HIDDEN_ID = UUID("33333333-3333-3333-3333-333333333333")
UNRETURNED_ID = UUID("44444444-4444-4444-4444-444444444444")


def _make_block(**kwargs: object) -> RetrievedBlock:
    defaults: dict = {
        "material_id": UUID("11111111-1111-1111-1111-111111111111"),
        "block_id": VISIBLE_ID,
        "content": "ニューラルネットワークの基礎知識",
        "title": "第1章",
        "retrieval_source": "keyword",
        "score": 1.0,
        "visible": True,
        "source_uri": "local://materials/lecture-01.txt",
    }
    return RetrievedBlock(**(defaults | kwargs))


class _FixedRetriever:
    def __init__(self, blocks: list[RetrievedBlock]):
        self._blocks = blocks

    async def search(
        self,
        query: str,  # noqa: ARG002 -- Retriever Protocol の引数
        course_slug: str | None = None,  # noqa: ARG002 -- Retriever Protocol の引数
        lecture_slug: str | None = None,  # noqa: ARG002 -- Retriever Protocol の引数
    ) -> list[RetrievedBlock]:
        return self._blocks


async def _answer(
    model: Model,
    *,
    retrievers: dict[RetrievalToolName, list[RetrievedBlock]],
    question: str = "ニューラルネットワークとは？",
    extra_instructions: str | None = None,
) -> TraceRecord:
    """エンジンに 1 回答えさせ、trace_sink に渡った記録を返す"""
    records: list[TraceRecord] = []
    engine = PydanticAIChatEngine(
        model=model,
        tool_factories=[
            build_retrieval_tool_factory(
                _FixedRetriever(blocks), tool_name=name, description="Search course materials."
            )
            for name, blocks in retrievers.items()
        ],
        usage_limits=DEFAULT_USAGE_LIMITS,
        extra_instructions=extra_instructions,
        trace_sink=records.append,
    )

    async for _ in engine.stream_response(question, ()):
        pass

    assert len(records) == 1
    return records[0]


def _declaring_model(used_block_ids: Sequence[UUID | str], answer_type: str = "grounded") -> Model:
    return make_scripted_chat_model(
        search_tool_name="keyword_search",
        answer_type=answer_type,
        used_block_ids=used_block_ids,
        result_text="教材に基づく回答です。",
    )


class TestTraceRecord:
    async def test_質問と回答とモデルとトークン数を記録する(self) -> None:
        record = await _answer(
            TestModel(call_tools=[], custom_output_text="回答です"),
            retrievers={},
            question="誤差逆伝播法とは？",
        )

        assert record.question == "誤差逆伝播法とは？"
        assert record.answer == "回答です"
        assert record.model == "test"
        assert record.input_tokens > 0
        assert record.output_tokens > 0
        assert record.elapsed_s >= 0
        assert record.started_at.tzinfo is not None

    async def test_性能計測を有効にしても回答とusageは変わらず本文を記録しない(self) -> None:
        measurements: list[dict] = []
        output_text = "回答本文は計測ログに含めない"
        baseline_engine = PydanticAIChatEngine(model=TestModel(custom_output_text=output_text))
        engine = PydanticAIChatEngine(
            model=TestModel(custom_output_text=output_text),
            performance_sink=measurements.append,
        )

        baseline_events = [event async for event in baseline_engine.stream_response("質問", ())]
        events = [event async for event in engine.stream_response("質問", ())]

        def text_events(items: list[object]) -> str:
            return "".join(
                getattr(event, "content", "")
                for event in items
                if event.__class__.__name__ == "TextDelta"
            )

        assert text_events(baseline_events) == text_events(events) == output_text
        baseline_usage = next(
            event for event in baseline_events if event.__class__.__name__ == "TokenUsage"
        )
        measured_usage = next(event for event in events if event.__class__.__name__ == "TokenUsage")
        assert baseline_usage == measured_usage
        assert len(measurements) == 1
        trace = measurements[0]
        model_requests = [item for item in trace["events"] if item["kind"] == "model_request"]
        assert trace["gpt_model_responses"] == len(model_requests)
        assert len(model_requests) >= 1
        assert trace["input_tokens_run_total"] > 0
        assert trace["output_tokens_run_total"] > 0
        assert trace["ttft_s"] is not None
        assert (
            sum(item["input_tokens"] for item in model_requests) == trace["input_tokens_run_total"]
        )
        assert (
            sum(item["output_tokens"] for item in model_requests)
            == trace["output_tokens_run_total"]
        )
        assert output_text not in json.dumps(trace, ensure_ascii=False)

    async def test_ツール呼び出しごとに名前と引数と返ったチャンクを返った順に記録する(self) -> None:
        first = _make_block(block_id=VISIBLE_ID, title="第1章")
        second = _make_block(block_id=HIDDEN_ID, title="下書き", visible=False)
        vector_hit = _make_block(
            block_id=UNRETURNED_ID, title="第2章", retrieval_source="vector", score=0.8
        )

        record = await _answer(
            TestModel(call_tools=["keyword_search", "vector_search"]),
            retrievers={"keyword_search": [first, second], "vector_search": [vector_hit]},
        )

        assert [(call.name, call.args) for call in record.tool_calls] == [
            ("keyword_search", {"query": "a"}),
            ("vector_search", {"query": "a"}),
        ]
        assert record.tool_calls[0].results == (
            TraceToolResult(
                block_id=VISIBLE_ID,
                title="第1章",
                retrieval_source="keyword",
                score=1.0,
                visible=True,
                excerpt="ニューラルネットワークの基礎知識",
            ),
            TraceToolResult(
                block_id=HIDDEN_ID,
                title="下書き",
                retrieval_source="keyword",
                score=1.0,
                visible=False,
                excerpt="ニューラルネットワークの基礎知識",
            ),
        )
        assert [result.block_id for result in record.tool_calls[1].results] == [UNRETURNED_ID]

    async def test_返ったチャンクの抜粋は本文の先頭120文字にする(self) -> None:
        content = "あ" * 120 + "い" * 10

        record = await _answer(
            TestModel(call_tools=["keyword_search"]),
            retrievers={"keyword_search": [_make_block(content=content)]},
        )

        assert record.tool_calls[0].results[0].excerpt == "あ" * 120

    async def test_検索で何も返らなかったツール呼び出しも記録する(self) -> None:
        record = await _answer(
            TestModel(call_tools=["keyword_search"]),
            retrievers={"keyword_search": []},
        )

        assert record.tool_calls == (
            TraceToolCall(name="keyword_search", args={"query": "a"}, results=()),
        )

    async def test_根拠の申告はツール呼び出しではなく申告として記録する(self) -> None:
        record = await _answer(
            _declaring_model([VISIBLE_ID]),
            retrievers={"keyword_search": [_make_block()]},
        )

        assert [call.name for call in record.tool_calls] == ["keyword_search"]
        assert record.answer_basis == DeclaredAnswerBasis(
            answer_type="grounded",
            declared_ids=(str(VISIBLE_ID),),
            accepted_ids=(VISIBLE_ID,),
            rejected=(),
        )
        assert record.citations == (TraceCitation(block_id=VISIBLE_ID, title="第1章"),)


class TestAnswerBasis:
    async def test_申告が呼ばれなかった回答は申告なしと記録する(self) -> None:
        record = await _answer(
            TestModel(call_tools=["keyword_search"]),
            retrievers={"keyword_search": [_make_block()]},
        )

        assert record.answer_basis is None
        assert record.citations == ()

    async def test_UUIDとして読めないIDはinvalid_uuidとして外し_書かれたとおりに残す(self) -> None:
        record = await _answer(
            _declaring_model([VISIBLE_ID, "chunk-1"]),
            retrievers={"keyword_search": [_make_block()]},
        )

        assert record.answer_basis is not None
        assert record.answer_basis.declared_ids == (str(VISIBLE_ID), "chunk-1")
        assert record.answer_basis.accepted_ids == (VISIBLE_ID,)
        assert record.answer_basis.rejected == (
            RejectedBlockId(block_id="chunk-1", reason="invalid_uuid"),
        )

    async def test_検索で返っていないIDはnot_returnedとして外す(self) -> None:
        record = await _answer(
            _declaring_model([VISIBLE_ID, UNRETURNED_ID]),
            retrievers={"keyword_search": [_make_block()]},
        )

        assert record.answer_basis is not None
        assert record.answer_basis.accepted_ids == (VISIBLE_ID,)
        assert record.answer_basis.rejected == (
            RejectedBlockId(block_id=str(UNRETURNED_ID), reason="not_returned"),
        )

    async def test_返ったが表示可でないIDはnot_visibleとして外し_引用に出さない(self) -> None:
        record = await _answer(
            _declaring_model([VISIBLE_ID, HIDDEN_ID]),
            retrievers={
                "keyword_search": [
                    _make_block(),
                    _make_block(block_id=HIDDEN_ID, title="下書き", visible=False),
                ]
            },
        )

        assert record.answer_basis is not None
        assert record.answer_basis.accepted_ids == (VISIBLE_ID,)
        assert record.answer_basis.rejected == (
            RejectedBlockId(block_id=str(HIDDEN_ID), reason="not_visible"),
        )
        assert record.citations == (TraceCitation(block_id=VISIBLE_ID, title="第1章"),)

    async def test_申告したanswer_typeを記録する(self) -> None:
        record = await _answer(
            _declaring_model([], answer_type="general_knowledge"),
            retrievers={"keyword_search": [_make_block()]},
        )

        assert record.answer_basis == DeclaredAnswerBasis(
            answer_type="general_knowledge", declared_ids=(), accepted_ids=(), rejected=()
        )


class TestSystemPrompt:
    async def test_モデルに渡したinstructions全体とそのSHA256の先頭12文字を記録する(self) -> None:
        record = await _answer(
            TestModel(call_tools=[]), retrievers={}, extra_instructions="追加の指示です。"
        )

        assert record.system_prompt.endswith("\n\n追加の指示です。")
        assert (
            record.system_prompt_sha256
            == (hashlib.sha256(record.system_prompt.encode("utf-8")).hexdigest()[:12])
        )

    async def test_システムプロンプトを1文変えるとハッシュが変わる(self) -> None:
        before = await _answer(
            TestModel(call_tools=[]), retrievers={}, extra_instructions="丁寧に答えてください。"
        )
        after = await _answer(
            TestModel(call_tools=[]), retrievers={}, extra_instructions="簡潔に答えてください。"
        )

        assert before.system_prompt_sha256 != after.system_prompt_sha256
