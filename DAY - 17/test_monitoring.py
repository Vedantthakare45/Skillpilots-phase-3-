import logging
import os

import pytest

from monitoring import Metrics, setup_logging, timed


def test_moving_average_uses_last_window():
    m = Metrics(window=3)
    for v in [100, 10, 20, 30]:
        m.record_latency(v)
    assert m.moving_average() == 20.0          # (10+20+30)/3
    assert m.snapshot()["avg_latency_ms"] == 40.0  # all four samples


def test_empty_metrics():
    snap = Metrics().snapshot()
    assert snap["avg_latency_ms"] is None
    assert snap["error_count"] == 0
    assert "NaN" in Metrics().to_prometheus()


def test_samples_are_bounded():
    m = Metrics(window=2, max_samples=5)
    for i in range(20):
        m.record_latency(i)
    assert m.snapshot()["samples"] == 5
    assert m.total_predictions == 20


def test_invalid_config():
    with pytest.raises(ValueError):
        Metrics(window=0)


def test_timed_records_latency_and_returns_value():
    m = Metrics()

    @timed(m)
    def add(a, b):
        return a + b

    assert add(1, 2) == 3
    assert m.total_predictions == 1
    assert m.snapshot()["avg_latency_ms"] >= 0


def test_timed_records_even_when_function_raises():
    m = Metrics()

    @timed(m)
    def boom():
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        boom()
    assert m.total_predictions == 1


def test_prometheus_format():
    m = Metrics()
    m.record_latency(5)
    m.record_error()
    text = m.to_prometheus()
    assert "ml_api_predictions_total 1" in text
    assert "ml_api_errors_total 1" in text
    assert "# TYPE ml_api_latency_avg_ms gauge" in text


def test_rotating_file_logger(tmp_path):
    logger = setup_logging(str(tmp_path), name="test-rotate", max_bytes=200, backup_count=2)
    for i in range(50):
        logger.info("message number %d with some padding to fill the file", i)
    for h in logger.handlers:
        h.flush()
    files = sorted(os.listdir(tmp_path))
    assert "api.log" in files
    assert "api.log.1" in files                 # rotated
    assert not any(f.endswith(".3") for f in files)  # backup_count respected
    # idempotent: no duplicate handlers
    before = len(logger.handlers)
    assert len(setup_logging(str(tmp_path), name="test-rotate").handlers) == before
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)
