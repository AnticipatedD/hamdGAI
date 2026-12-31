"""Prometheus metrics exporter and structured error tracking for hamdGAI."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from prometheus_client import Counter, REGISTRY


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hamdgai.metrics_exporter")

ErrorReporterFn = Callable[[Dict[str, Any]], None]


def _get_or_create_counter(
    name: str,
    documentation: str,
    labelnames: List[str],
    registry: Any = REGISTRY,
) -> Counter:
    """Return an existing Prometheus Counter if already registered, else create it."""
    existing = getattr(registry, "_names_to_collectors", {}).get(name)
    if isinstance(existing, Counter):
        return existing
    try:
        return Counter(name, documentation, labelnames=labelnames, registry=registry)
    except ValueError:
        collector = getattr(registry, "_names_to_collectors", {}).get(name)
        if isinstance(collector, Counter):
            return collector
        raise


class ErrorTracker:
    """Structured error tracker capturing runtime exceptions with safe fallback handling."""

    def __init__(
        self,
        service_name: str = "hamdgai",
        environment: str = "production",
        reporter: Optional[ErrorReporterFn] = None,
        max_events: int = 256,
    ) -> None:
        self.service_name = service_name or "hamdgai"
        self.environment = environment or "production"
        self.reporter = reporter
        self.max_events = max(1, int(max_events))
        self._events: List[Dict[str, Any]] = []

    def capture_exception(
        self,
        error: Exception | str,
        component: str = "runtime",
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Record an error event in memory, log it, and forward to an optional reporter."""
        event: Dict[str, Any] = {
            "service": self.service_name,
            "environment": self.environment,
            "component": component or "runtime",
            "error_type": type(error).__name__ if isinstance(error, Exception) else "Error",
            "message": str(error) if error is not None else "unknown error",
            "context": dict(context) if isinstance(context, dict) else {},
        }
        try:
            self._events.append(event)
            if len(self._events) > self.max_events:
                self._events = self._events[-self.max_events :]

            logger.error(
                "Captured error event",
                extra={"error_event": event},
            )

            if callable(self.reporter):
                self.reporter(dict(event))
        except Exception as reporter_exc:
            logger.warning(
                "Error reporter callback failed; event retained in local buffer: %s",
                reporter_exc,
            )
        return event

    @property
    def recent_events(self) -> List[Dict[str, Any]]:
        """Return a shallow copy of recorded error events."""
        return list(self._events)


class TelemetryCollector:
    """Collects task, tool, token, and error telemetry for hamdGAI."""

    def __init__(
        self,
        registry: Any = REGISTRY,
        error_tracker: Optional[ErrorTracker] = None,
    ) -> None:
        self.registry = registry
        self.error_tracker = (
            error_tracker
            if error_tracker is not None
            else ErrorTracker(service_name="hamdgai", environment="production")
        )
        self.tasks_total = _get_or_create_counter(
            "hamdgai_tasks_total",
            "Total number of tasks recorded by hamdGAI.",
            ["task"],
            registry=self.registry,
        )
        self.tools_total = _get_or_create_counter(
            "hamdgai_tools_total",
            "Total number of tool invocations recorded by hamdGAI.",
            ["tool"],
            registry=self.registry,
        )
        self.tokens_total = _get_or_create_counter(
            "hamdgai_tokens_total",
            "Total number of tokens consumed by model in hamdGAI.",
            ["model"],
            registry=self.registry,
        )
        self.errors_total = _get_or_create_counter(
            "hamdgai_errors_total",
            "Total number of errors captured by hamdGAI error tracking.",
            ["component"],
            registry=self.registry,
        )

    def record_task(self, task_name: str, count: float = 1.0) -> None:
        """Increment task counter safely with default fallback."""
        label = str(task_name) if task_name else "unknown_task"
        amount = float(count) if count and count > 0 else 1.0
        try:
            self.tasks_total.labels(task=label).inc(amount)
        except Exception as exc:
            logger.exception("Failed recording task metric '%s': %s", label, exc)
            self.error_tracker.capture_exception(exc, component="telemetry.record_task")

    def record_tool(self, tool_name: str, count: float = 1.0) -> None:
        """Increment tool invocation counter safely with default fallback."""
        label = str(tool_name) if tool_name else "unknown_tool"
        amount = float(count) if count and count > 0 else 1.0
        try:
            self.tools_total.labels(tool=label).inc(amount)
        except Exception as exc:
            logger.exception("Failed recording tool metric '%s': %s", label, exc)
            self.error_tracker.capture_exception(exc, component="telemetry.record_tool")

    def record_tokens(self, model_name: str, token_count: float) -> None:
        """Increment token counter safely with non-negative fallback."""
        label = str(model_name) if model_name else "unknown_model"
        try:
            numeric_tokens = float(token_count)
            if numeric_tokens < 0:
                logger.warning("Negative token count %s clamped to 0.0 for model '%s'", numeric_tokens, label)
                numeric_tokens = 0.0
            self.tokens_total.labels(model=label).inc(numeric_tokens)
        except Exception as exc:
            logger.exception("Failed recording token metric for model '%s': %s", label, exc)
            self.error_tracker.capture_exception(exc, component="telemetry.record_tokens")

    def record_error(
        self,
        error: Exception | str,
        component: str = "runtime",
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Increment error counter and route error details through ErrorTracker."""
        comp_label = str(component) if component else "runtime"
        try:
            self.errors_total.labels(component=comp_label).inc(1.0)
        except Exception as exc:
            logger.warning("Failed incrementing hamdgai_errors_total: %s", exc)
        return self.error_tracker.capture_exception(
            error=error,
            component=comp_label,
            context=context,
        )
