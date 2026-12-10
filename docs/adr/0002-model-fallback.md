# 2. Physics-based fallback when model artifacts are absent

**Status:** accepted

The trained ONNX models are not distributed with the repository, so CI and the
hosted demo cannot run them.

**Decision:** a `Predictor` interface with two implementations. `auto` mode uses
the ONNX ensemble when all artifacts exist and otherwise the envelope-analysis
predictor. The active backend is reported by `/health`, every prediction, and
the dashboard.

**Consequences:** the full pipeline (features, uncertainty, persistence, UI) is
exercised end to end without the artifacts, and nobody can mistake demo output
for the trained model's.
