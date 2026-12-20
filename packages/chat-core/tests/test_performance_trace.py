"""性能トレースが本文を保存せず、メトリクスだけを集計することを確かめる。"""

import asyncio
import json
from types import SimpleNamespace

from quri_chat_core.infrastructure.performance_trace import (
    PerformanceTrace,
    collect_performance,
    record_performance_event,
    request_size_summary,
)


def test_request_size_summary_records_sizes_but_not_contents() -> None:
    question = "秘密の質問"
    material = "非公開教材の本文"
    messages = [
        SimpleNamespace(parts=[SimpleNamespace(part_kind="user-prompt", content="過去の質問")]),
        SimpleNamespace(parts=[SimpleNamespace(part_kind="text", content="過去回答")]),
        SimpleNamespace(
            instructions="system prompt",
            parts=[
                SimpleNamespace(part_kind="user-prompt", content=question),
                SimpleNamespace(
                    part_kind="tool-return", tool_name="vector_search", content=material
                ),
            ],
        ),
    ]
    parameters = SimpleNamespace(
        function_tools=[{"name": "vector_search", "description": "search"}]
    )

    summary = request_size_summary(messages, parameters, "gpt-5.6-luna")

    assert summary["system_prompt_chars"] == len("system prompt")
    assert summary["current_question_chars"] == len(question)
    assert summary["conversation_history_chars"] == len("過去の質問\n過去回答")
    assert summary["search_result_chars"] == len(material)
    serialized = json.dumps(summary, ensure_ascii=False)
    assert question not in serialized
    assert material not in serialized
    assert sum(summary["estimated_tokens"].values()) > 0


def test_performance_context_is_propagated_to_worker_threads() -> None:
    trace = PerformanceTrace(model_name="test-model", question_chars=4)

    async def record_from_worker() -> None:
        with collect_performance(trace):
            await asyncio.to_thread(record_performance_event, {"kind": "embedding"})

    asyncio.run(record_from_worker())

    assert trace.events == [{"kind": "embedding"}]


def test_failed_trace_reports_status_without_exception_text() -> None:
    trace = PerformanceTrace(model_name="test-model", question_chars=4)
    trace.record({"kind": "model_request", "completed": False})

    record = trace.as_dict(
        elapsed_s=0.25,
        input_tokens=0,
        output_tokens=0,
        request_count=0,
        status="failed",
        run_usage_available=False,
    )

    assert record["status"] == "failed"
    assert record["run_usage_available"] is False
    assert "error" not in record
