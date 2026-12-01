"""Measure model prediction including lazy iteration, excluding serialization."""
from core.telemetry import timed_stage


@timed_stage("inference_ms")
def predict_results(model, **kwargs):
    # Paddle predict may return a lazy generator: consume it inside the timer.
    return list(model.predict(**kwargs))
