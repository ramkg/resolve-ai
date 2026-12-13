"""OpenTelemetry tracing and token/latency/cost accounting across retrieval, MCP, and LLM spans."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from resolveai.config import get_settings

# USD per 1M tokens (input, output)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "mock-fast": (0.15, 0.60),
    "mock-reasoning": (2.50, 10.00),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute estimated USD cost for a single LLM call."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (1.00, 3.00))
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
    return round(cost, 6)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token) for offline accounting & budget enforcement."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class RecordedSpan:
    name: str
    trace_id: str
    span_id: str
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)


class InMemorySpanCollector(SpanExporter):
    """Thread-safe bounded ring buffer of finished OTel spans for tests and observability."""

    def __init__(self, max_spans: int = 500) -> None:
        self._lock = threading.Lock()
        self._spans: list[RecordedSpan] = []
        self._max_spans = max_spans

    def export(self, spans: Any) -> SpanExportResult:
        with self._lock:
            for sp in spans:
                assert isinstance(sp, ReadableSpan)
                start_ns = sp.start_time or 0
                end_ns = sp.end_time or start_ns
                dur_ms = max(0.0, (end_ns - start_ns) / 1_000_000.0)
                ctx = sp.get_span_context()
                self._spans.append(
                    RecordedSpan(
                        name=sp.name,
                        trace_id=f"{ctx.trace_id:032x}",
                        span_id=f"{ctx.span_id:016x}",
                        duration_ms=round(dur_ms, 3),
                        attributes=dict(sp.attributes or {}),
                    )
                )
            if len(self._spans) > self._max_spans:
                self._spans = self._spans[-self._max_spans :]
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def snapshot(self) -> list[RecordedSpan]:
        with self._lock:
            return list(self._spans)

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()


_tracer_lock = threading.Lock()
_initialized = False
_collector = InMemorySpanCollector()


def init_tracing() -> trace.Tracer:
    global _initialized
    with _tracer_lock:
        if not _initialized:
            settings = get_settings()
            provider = TracerProvider(
                resource=Resource.create({"service.name": settings.otel_service_name})
            )
            provider.add_span_processor(SimpleSpanProcessor(_collector))
            if settings.otel_console_export:
                provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
            trace.set_tracer_provider(provider)
            _initialized = True
    return trace.get_tracer("resolveai")


def get_span_collector() -> InMemorySpanCollector:
    init_tracing()
    return _collector


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[trace.Span]:
    tracer = init_tracing()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, value)
        yield span
