"""Reading a preprocessing trace in the tests."""

from bigocrpdf.services.ocr.geometry_trace import GeometryStep, GeometryTrace


def step_named(trace: GeometryTrace, step: str) -> GeometryStep | None:
    """The most recent record for ``step``."""
    return next((record for record in reversed(trace.steps) if record.step == step), None)


def applied_steps(trace: GeometryTrace) -> list[str]:
    """The corrections that changed the image, in order."""
    return [record.step for record in trace.steps if record.applied]
