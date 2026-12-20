"""Opt-in metrics for measuring a single Quri answer without recording its text."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

_active_trace: ContextVar[PerformanceTrace | None] = ContextVar(
    "quri_performance_trace", default=None
)


def estimate_gpt_cost(
    model_name: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int,
    cache_write_tokens: int,
) -> float | None:
    """Estimate current standard GPT-5.6 Luna text-token cost; return None for other models."""
    if model_name != "gpt-5.6-luna":
        return None
    cached = min(max(cached_input_tokens, 0), max(input_tokens, 0))
    cache_write = min(max(cache_write_tokens, 0), max(input_tokens - cached, 0))
    uncached = max(input_tokens - cached - cache_write, 0)
    return (uncached * 0.20 + cached * 0.02 + cache_write * 0.25 + output_tokens * 1.20) / 1_000_000


def estimate_tokens(text: str, model_name: str) -> tuple[int, str]:
    """Estimate text tokens with the model tokenizer when available; never treat estimates as usage."""
    try:
        import tiktoken

        try:
            encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            encoding = tiktoken.get_encoding("o200k_base")
        return len(encoding.encode(text)), f"tiktoken:{encoding.name}"
    except ImportError:
        return math.ceil(len(text) / 4), "rough:chars_div_4"


def _json_chars(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def _part_text(part: Any) -> str:
    value = getattr(part, "content", None)
    if value is not None:
        return value if isinstance(value, str) else _json_chars(value)
    if getattr(part, "part_kind", "") == "tool-call":
        return _json_chars(
            {"tool_name": getattr(part, "tool_name", ""), "args": getattr(part, "args", None)}
        )
    return ""


def _tool_definition(tool: Any) -> dict[str, Any]:
    if isinstance(tool, dict):
        return tool
    return {
        key: getattr(tool, key)
        for key in ("name", "description", "parameters_json_schema", "json_schema", "strict")
        if getattr(tool, key, None) is not None
    }


def request_size_summary(messages: list[Any], parameters: Any, model_name: str) -> dict[str, Any]:
    """Return lengths and estimates only; message and tool contents are not retained."""
    system_text: set[str] = set()
    user_text: list[str] = []
    search_text: list[str] = []
    other_text: list[str] = []
    for message in messages:
        instructions = getattr(message, "instructions", None)
        if isinstance(instructions, str):
            system_text.add(instructions)
        for part in getattr(message, "parts", ()):
            kind = getattr(part, "part_kind", "")
            text = _part_text(part)
            if kind in {"system-prompt", "instructions"}:
                system_text.add(text)
            elif kind == "user-prompt":
                user_text.append(text)
            elif kind == "tool-return" and getattr(part, "tool_name", "") in {
                "vector_search",
                "keyword_search",
            }:
                search_text.append(text)
            elif text:
                other_text.append(text)

    tool_definitions = [_tool_definition(tool) for tool in parameters.function_tools]
    output_object = getattr(parameters, "output_object", None)
    if output_object is not None:
        tool_definitions.append(_tool_definition(output_object))
    tool_text = _json_chars(tool_definitions)
    current_question = user_text[-1] if user_text else ""
    conversation_history = [*user_text[:-1], *other_text]
    buckets = {
        "system_prompt": "\n".join(sorted(system_text)),
        "current_question": current_question,
        "conversation_history": "\n".join(conversation_history),
        "search_tool_results": "\n".join(search_text),
        "tool_definitions": tool_text,
    }
    estimates = {name: estimate_tokens(text, model_name) for name, text in buckets.items()}
    methods = sorted({method for _, method in estimates.values()})
    return {
        "request_message_count": len(messages),
        "system_prompt_chars": len(buckets["system_prompt"]),
        "current_question_chars": len(buckets["current_question"]),
        "conversation_history_chars": len(buckets["conversation_history"]),
        "search_result_chars": len(buckets["search_tool_results"]),
        "tool_definition_chars": len(buckets["tool_definitions"]),
        "estimated_tokens": {name: value for name, (value, _) in estimates.items()},
        "token_estimator": methods,
    }


@dataclass
class PerformanceTrace:
    """One-answer accumulator. Events contain measurements and identifiers, never document text."""

    model_name: str
    question_chars: int
    trace_id: str = field(default_factory=lambda: str(uuid4()))
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    started: float = field(default_factory=time.perf_counter)
    events: list[dict[str, Any]] = field(default_factory=list)
    first_text_at: float | None = None

    def record(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    def as_dict(
        self,
        *,
        elapsed_s: float,
        input_tokens: int,
        output_tokens: int,
        request_count: int,
        status: str = "completed",
        run_usage_available: bool = True,
    ) -> dict[str, Any]:
        model_events = [event for event in self.events if event.get("kind") == "model_request"]
        embedding_events = [event for event in self.events if event.get("kind") == "embedding"]
        event_costs = [
            event.get("cost_estimate_usd") for event in [*model_events, *embedding_events]
        ]
        cost_known = all(cost is not None for cost in event_costs)
        return {
            "schema_version": 1,
            "trace_id": self.trace_id,
            "started_at": self.started_at,
            "finished_at": datetime.now(UTC).isoformat(),
            "model": self.model_name,
            "status": status,
            "run_usage_available": run_usage_available,
            "question_chars": self.question_chars,
            "elapsed_s": round(elapsed_s, 4),
            "ttft_s": round(self.first_text_at - self.started, 4)
            if self.first_text_at is not None
            else None,
            "gpt_model_responses": request_count,
            "gpt_request_invocations": len(model_events),
            "input_tokens_run_total": input_tokens,
            "output_tokens_run_total": output_tokens,
            "cached_input_tokens_run_total": sum(
                int(event.get("cache_read_tokens", 0)) for event in model_events
            ),
            "embedding_api_calls": len(embedding_events),
            "cost_estimate_usd": round(sum(event_costs), 8) if cost_known else None,
            "cost_status": "standard_rate_estimate" if cost_known else "unknown_model_or_usage",
            "events": self.events,
        }


class PerformanceTraceLog:
    """Append metadata-only measurements to a local JSONL file."""

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()

    def __call__(self, record: dict[str, Any]) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            with self._lock, self._path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
        except OSError:
            # Opt-in measurement must never prevent a Quri answer from completing.
            return


@contextmanager
def collect_performance(trace: PerformanceTrace) -> Iterator[None]:
    token = _active_trace.set(trace)
    try:
        yield
    finally:
        _active_trace.reset(token)


def record_performance_event(event: dict[str, Any]) -> None:
    trace = _active_trace.get()
    if trace is not None:
        trace.record(event)


def performance_trace_active() -> bool:
    return _active_trace.get() is not None


def set_first_text_time() -> None:
    trace = _active_trace.get()
    if trace is not None and trace.first_text_at is None:
        trace.first_text_at = time.perf_counter()
