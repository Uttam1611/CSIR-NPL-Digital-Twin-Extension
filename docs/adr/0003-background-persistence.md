# 3. Persist inference cycles after the response, and fail soft

**Status:** accepted

Dataset logging must not add latency to the control loop or make inference
depend on database availability.

**Decision:** inserts run as FastAPI background tasks after the response is
sent. The repository catches and logs storage errors; startup falls back to an
in-memory store if PostgreSQL is unreachable.

**Consequences:** a database outage loses rows rather than predictions. Losses
are visible through logs and the `dt_persist_failures_total` metric.
