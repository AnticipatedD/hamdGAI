"""Service liveness, readiness, and error-tracked health checks for hamdGAI."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import time
from typing import Any, Callable, Dict, Optional

from metrics_exporter import ErrorTracker, TelemetryCollector


DEFAULT_SERVICE_NAME = "hamdgai"
DEFAULT_VERSION = "1.0.0"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hamdgai.health")

HealthCheckFn = Callable[[], bool | Dict[str, Any]]


class HealthMonitor:
    """Evaluates service liveness and dependency readiness with error tracking."""

    def __init__(
        self,
        service_name: str = DEFAULT_SERVICE_NAME,
        version: str = DEFAULT_VERSION,
        collector: Optional[TelemetryCollector] = None,
        error_tracker: Optional[ErrorTracker] = None,
        checks: Optional[Dict[str, HealthCheckFn]] = None,
    ) -> None:
        self.service_name = service_name or DEFAULT_SERVICE_NAME
        self.version = version or DEFAULT_VERSION
        self._started_monotonic = time.monotonic()
        self.collector = collector if collector is not None else TelemetryCollector()
        self.error_tracker = (
            error_tracker
            if error_tracker is not None
            else self.collector.error_tracker
        )
        self.checks: Dict[str, HealthCheckFn] = dict(checks) if checks else {}

    def register_check(self, name: str, check_fn: HealthCheckFn) -> None:
        """Register or replace a named readiness check callable."""
        if not name or not isinstance(name, str):
            raise ValueError("Health check name must be a non-empty string.")
        if not callable(check_fn):
            raise ValueError(f"Health check '{name}' must be callable.")
        self.checks[name] = check_fn
        logger.info("Registered health check", extra={"check_name": name})

    def uptime_seconds(self) -> float:
        """Return elapsed runtime in seconds since monitor creation."""
        return round(max(0.0, time.monotonic() - self._started_monotonic), 3)

    def liveness(self) -> Dict[str, Any]:
        """Return lightweight process liveness payload."""
        return {
            "status": "alive",
            "service": self.service_name,
            "version": self.version,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "uptime_seconds": self.uptime_seconds(),
            "tracked_errors": len(self.error_tracker.recent_events),
        }

    def readiness(self) -> Dict[str, Any]:
        """Run registered checks, capture failures in ErrorTracker, and report status."""
        check_results: Dict[str, Dict[str, Any]] = {}
        all_healthy = True

        for name, check_fn in self.checks.items():
            started = time.perf_counter()
            try:
                raw_outcome = check_fn()
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

                if isinstance(raw_outcome, dict):
                    passed = bool(raw_outcome.get("healthy", False))
                    detail = raw_outcome.get("detail", "ok" if passed else "check reported unhealthy")
                else:
                    passed = bool(raw_outcome)
                    detail = "ok" if passed else "check returned False"

                check_results[name] = {
                    "healthy": passed,
                    "latency_ms": latency_ms,
                    "detail": detail,
                }
                if not passed:
                    all_healthy = False
                    self.collector.record_error(
                        error=RuntimeError(f"Health check '{name}' failed: {detail}"),
                        component=f"health.{name}",
                        context={"latency_ms": latency_ms},
                    )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                all_healthy = False
                check_results[name] = {
                    "healthy": False,
                    "latency_ms": latency_ms,
                    "detail": str(exc),
                }
                logger.exception("Health check '%s' raised an exception: %s", name, exc)
                self.collector.record_error(
                    error=exc,
                    component=f"health.{name}",
                    context={"latency_ms": latency_ms},
                )

        status = "healthy" if all_healthy else "degraded"
        return {
            "status": status,
            "healthy": all_healthy,
            "service": self.service_name,
            "version": self.version,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "uptime_seconds": self.uptime_seconds(),
            "checks": check_results,
            "recent_errors": self.error_tracker.recent_events[-10:],
        }


def create_health_router(monitor: Optional[HealthMonitor] = None) -> Any:
    """Create a FastAPI APIRouter exposing /health, /health/live, and /health/ready."""
    try:
        from fastapi import APIRouter
        from fastapi.responses import JSONResponse
    except ImportError as exc:
        raise RuntimeError(
            "FastAPI is required to build HTTP health routes; install fastapi to enable."
        ) from exc

    active_monitor = monitor if monitor is not None else HealthMonitor()
    router = APIRouter(tags=["health"])

    @router.get("/health")
    @router.get("/health/live")
    def live_probe() -> Dict[str, Any]:
        return active_monitor.liveness()

    @router.get("/health/ready")
    def ready_probe() -> JSONResponse:
        report = active_monitor.readiness()
        status_code = 200 if report["healthy"] else 503
        return JSONResponse(status_code=status_code, content=report)

    return router
