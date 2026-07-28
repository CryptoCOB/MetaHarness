"""
MetaHarness — Runtime-Neutral Agent Operating System

Vanta owns cognition and memory.
MetaHarness owns orchestration and translation.
Drivers own runtime-specific mechanics.
Backends execute turns.
Policy remains host-controlled.
"""

__version__ = "0.1.0"
__schema_version__ = "vanta.hir.v1"

from .core import (
    MetaHarness,
    UniversalHarnessDriver,
    DriverRegistry,
    SessionHandle,
    SessionCheckpoint,
)
