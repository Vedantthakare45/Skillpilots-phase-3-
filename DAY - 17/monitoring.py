"""Logging and metrics helpers for the prediction API (standard library only).

- setup_logging():  rotating file logger for API logs
- Metrics:          thread-safe in-memory latency list, moving averages, error count
- timed():          decorator that measures how long a call takes and records it
"""

import functools
import logging
import os
import threading
import time
from collections import deque
from logging.handlers import RotatingFileHandler

LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


# --------------------------------------------------------------------------
# Step 1: logger with a rotating file handler
# --------------------------------------------------------------------------
def setup_logging(log_dir=None, name="ml-api", max_bytes=1_000_000, backup_count=3):
    """Configure and return the API logger.

    Writes to <log_dir>/api.log, rotating at `max_bytes` and keeping
    `backup_count` old files (api.log.1, api.log.2, ...). Also logs to the console.
    Safe to call more than once (handlers are not duplicated).
    """
    log_dir = log_dir or os.environ.get("LOG_DIR", "logs")
    logger = logging.getLogger(name)
    logger.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    logger.propagate = False

    # Only our own handlers count as "already configured" (other code, such as
    # test frameworks, may attach handlers of its own to the same logger).
    if any(getattr(h, "_ml_api", False) for h in logger.handlers):
        return logger

    formatter = logging.Formatter(LOG_FORMAT)
    console = logging.StreamHandler()
    console._ml_api = True
    console.setFormatter(formatter)
    logger.addHandler(console)

    try:
        os.makedirs(log_dir, exist_ok=True)
        file_handler = RotatingFileHandler(
            os.path.join(log_dir, "api.log"),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler._ml_api = True
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as e:  # e.g. read-only filesystem: keep serving, log to console only
        logger.warning("File logging disabled (%s)", e)
    return logger


# --------------------------------------------------------------------------
# Step 3: in-memory latency list + moving averages, error counter
# --------------------------------------------------------------------------
class Metrics:
    """Thread-safe aggregate of prediction latency (ms) and error counts.

    Only the most recent `max_samples` latencies are kept, so memory stays bounded.
    """

    def __init__(self, window=50, max_samples=1000):
        if window < 1 or max_samples < 1:
            raise ValueError("window and max_samples must be >= 1")
        self.window = window
        self._latencies = deque(maxlen=max_samples)  # milliseconds
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.error_count = 0
        self.started_at = time.time()

    def record_latency(self, ms: float) -> None:
        with self._lock:
            self._latencies.append(float(ms))
            self.total_predictions += 1

    def record_error(self) -> None:
        with self._lock:
            self.error_count += 1

    def moving_average(self, window=None):
        """Average of the last `window` latencies in ms (None if no data yet)."""
        window = window or self.window
        with self._lock:
            recent = list(self._latencies)[-window:]
        return round(sum(recent) / len(recent), 3) if recent else None

    def snapshot(self) -> dict:
        with self._lock:
            data = list(self._latencies)
            total, errors = self.total_predictions, self.error_count
        recent = data[-self.window:]
        return {
            "total_predictions": total,
            "error_count": errors,
            "avg_latency_ms": round(sum(data) / len(data), 3) if data else None,
            "moving_avg_latency_ms": round(sum(recent) / len(recent), 3) if recent else None,
            "max_latency_ms": round(max(data), 3) if data else None,
            "window": self.window,
            "samples": len(data),
            "uptime_seconds": round(time.time() - self.started_at, 1),
        }

    def to_prometheus(self) -> str:
        """Render the metrics in Prometheus text exposition format."""
        s = self.snapshot()

        def num(v):
            return "NaN" if v is None else v

        lines = [
            "# HELP ml_api_predictions_total Prediction calls measured.",
            "# TYPE ml_api_predictions_total counter",
            f"ml_api_predictions_total {s['total_predictions']}",
            "# HELP ml_api_errors_total Failed /predict requests (invalid input or server error).",
            "# TYPE ml_api_errors_total counter",
            f"ml_api_errors_total {s['error_count']}",
            "# HELP ml_api_latency_avg_ms Average prediction latency over retained samples (ms).",
            "# TYPE ml_api_latency_avg_ms gauge",
            f"ml_api_latency_avg_ms {num(s['avg_latency_ms'])}",
            f"# HELP ml_api_latency_moving_avg_ms Moving average over the last {s['window']} predictions (ms).",
            "# TYPE ml_api_latency_moving_avg_ms gauge",
            f"ml_api_latency_moving_avg_ms {num(s['moving_avg_latency_ms'])}",
            "# HELP ml_api_latency_max_ms Maximum prediction latency over retained samples (ms).",
            "# TYPE ml_api_latency_max_ms gauge",
            f"ml_api_latency_max_ms {num(s['max_latency_ms'])}",
            "# HELP ml_api_uptime_seconds Seconds since the service started.",
            "# TYPE ml_api_uptime_seconds gauge",
            f"ml_api_uptime_seconds {s['uptime_seconds']}",
        ]
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Step 2: decorator that measures execution time of prediction calls
# --------------------------------------------------------------------------
def timed(metrics: Metrics, logger: logging.Logger = None):
    """Decorator: time the wrapped call and record the latency in `metrics`.

    The latency is recorded even if the call raises; the exception is re-raised.
    """

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                ms = (time.perf_counter() - start) * 1000
                metrics.record_latency(ms)
                if logger:
                    logger.info("%s took %.3f ms", func.__name__, ms)

        return wrapper

    return decorator
