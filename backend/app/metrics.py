"""Prometheus metrics, exposed at ``GET /metrics``."""

from prometheus_client import Counter, Histogram

REQUESTS = Counter("dt_http_requests_total", "HTTP requests", ["method", "route", "status"])
REQUEST_LATENCY = Histogram("dt_http_request_seconds", "HTTP request latency", ["route"])
INFERENCE_LATENCY = Histogram(
    "dt_inference_seconds",
    "Feature extraction + model inference latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTIONS = Counter("dt_predictions_total", "Predictions by class", ["fault_class"])
PERSIST_FAILURES = Counter("dt_persist_failures_total", "Inference cycles that failed to persist")
