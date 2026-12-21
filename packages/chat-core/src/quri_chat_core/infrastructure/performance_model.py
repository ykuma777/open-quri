"""Optional Pydantic AI model wrapper for per-request, content-free measurements."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestParameters, ModelSettings, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel

from quri_chat_core.infrastructure.performance_trace import (
    estimate_gpt_cost,
    record_performance_event,
    request_size_summary,
)


def _usage_fields(model_name: str, usage: Any) -> dict[str, Any]:
    input_tokens = int(getattr(usage, "input_tokens", 0))
    output_tokens = int(getattr(usage, "output_tokens", 0))
    cache_read_tokens = int(getattr(usage, "cache_read_tokens", 0))
    cache_write_tokens = int(getattr(usage, "cache_write_tokens", 0))
    unmeasured_requests = int(getattr(usage, "unmeasured_requests", 0))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "output_reasoning_tokens": int(getattr(usage, "output_reasoning_tokens", 0)),
        "unmeasured_requests": unmeasured_requests,
        "usage_details": dict(getattr(usage, "details", {}) or {}),
        "cost_estimate_usd": estimate_gpt_cost(
            model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
        )
        if not unmeasured_requests
        else None,
    }


def _safe_size_summary(
    messages: list[ModelMessage], parameters: ModelRequestParameters, model_name: str
) -> dict[str, Any]:
    try:
        return request_size_summary(messages, parameters, model_name)
    except Exception:  # noqa: BLE001 -- telemetry must never break a model request
        return {"size_summary_available": False}


class PerformanceModel(WrapperModel):
    """Pass-through model wrapper; emits one metadata record per Pydantic AI request."""

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        started = time.perf_counter()
        summary = _safe_size_summary(messages, model_request_parameters, self.model_name)
        response: ModelResponse | None = None
        try:
            response = await self.wrapped.request(
                messages, model_settings, model_request_parameters
            )
            return response
        finally:
            event: dict[str, Any] = {
                "kind": "model_request",
                "streaming": False,
                "model": self.model_name,
                "elapsed_s": round(time.perf_counter() - started, 4),
                "completed": response is not None,
                **summary,
            }
            if response is not None:
                event.update(_usage_fields(self.model_name, response.usage))
                event["provider_response_id_present"] = bool(response.provider_response_id)
            record_performance_event(event)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        started = time.perf_counter()
        summary = _safe_size_summary(messages, model_request_parameters, self.model_name)
        response_stream: StreamedResponse | None = None
        try:
            async with self.wrapped.request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as response_stream:
                yield response_stream
        finally:
            elapsed = time.perf_counter() - started
            event: dict[str, Any] = {
                "kind": "model_request",
                "streaming": True,
                "model": self.model_name,
                "elapsed_s": round(elapsed, 4),
                "ttft_s": response_stream.time_to_first_chunk(started)
                if response_stream is not None
                else None,
                "completed": response_stream is not None
                and response_stream.get().state == "complete",
                **summary,
            }
            if response_stream is not None:
                event.update(_usage_fields(self.model_name, response_stream.usage))
                event["provider_response_id_present"] = bool(response_stream.provider_response_id)
            record_performance_event(event)
