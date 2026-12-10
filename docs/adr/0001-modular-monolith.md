# 1. One FastAPI service instead of separate inference and dashboard APIs

**Status:** accepted

The original system split work across an inference server, serverless dashboard
functions backed by a key-value store, and an MQTT broker. For a single motor
this meant three deployments and two state stores for one data flow.

**Decision:** one FastAPI service owns inference, telemetry and the command
queue, with clear internal module boundaries (`inference`, `uncertainty`,
`storage`, `telemetry`). The dashboard is a static site.

**Consequences:** one deployment and one place to observe. Live telemetry state
is in-process, so the API runs as a single instance; history is durable in
PostgreSQL. If several instances are needed, the `TelemetryHub` interface can be
backed by Redis without touching the routes.
