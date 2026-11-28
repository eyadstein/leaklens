"""Bounded-memory engine for datasets that do not fit in RAM.

Public surface:

* :class:`ResourceBudget` - every ceiling one audit may consume.
* :func:`audit_large` - a complete audit of a file (or a train/test pair)
  without loading it into one DataFrame.
* :func:`describe_large` - bounded metadata and preview for the workspace.
* :class:`ScaleError` - the closed resource/input error vocabulary.
"""

from .budget import (
    CancelToken,
    Deadline,
    ProgressFn,
    ResourceBudget,
    ScaleError,
    TempWorkspace,
    planned_temp_bytes,
    preflight,
)
from .inputs import iter_chunks, probe, streamable

__all__ = [
    "CancelToken",
    "Deadline",
    "ProgressFn",
    "ResourceBudget",
    "ScaleError",
    "TempWorkspace",
    "audit_large",
    "describe_large",
    "iter_chunks",
    "planned_temp_bytes",
    "preflight",
    "probe",
    "streamable",
]


def __getattr__(name: str):
    # Keep the import graph light: the engine pulls in the detector builders,
    # which in turn import sklearn-free leakage helpers only.
    if name in {"audit_large", "describe_large"}:
        from . import audit as _audit

        return getattr(_audit, name)
    raise AttributeError(name)
