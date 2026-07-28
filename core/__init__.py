"""Universal harness driver interface — runtime-specific adapter contract.

Every backend driver converts:
  HIR → native runtime input
  native runtime events → HIR events

That makes the runtime replaceable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterable, AsyncIterator, Dict, List, Optional

from metaharness.core.canonical.session import (
    RuntimeId,
    SessionHandle,
    SessionCheckpoint,
)
from metaharness.core.canonical.turn import AgentTurn, AgentResult
from metaharness.core.canonical.events import HarnessEvent
from metaharness.core.canonical.capabilities import RuntimeCapabilities
from metaharness.core.canonical.tools import CanonicalTool


class UniversalHarnessDriver(ABC):
    """Abstract base for all runtime drivers.

    Each driver translates between HIR and a specific runtime's native format.
    """

    @property
    @abstractmethod
    def runtime(self) -> RuntimeId:
        ...

    @property
    @abstractmethod
    def driver_version(self) -> str:
        ...

    @abstractmethod
    async def probe_capabilities(self) -> RuntimeCapabilities:
        """Probe the runtime to discover its capabilities."""
        ...

    @abstractmethod
    async def create_session(
        self,
        options: Optional[Dict[str, Any]] = None,
    ) -> SessionHandle:
        """Create a new session on the runtime."""
        ...

    @abstractmethod
    async def attach_session(self, session: SessionHandle) -> None:
        """Attach to an existing session on the runtime."""
        ...

    @abstractmethod
    async def resume_session(self, session: SessionHandle) -> None:
        """Resume a checkpointed session."""
        ...

    @abstractmethod
    async def render_turn(
        self,
        turn: AgentTurn,
        capabilities: RuntimeCapabilities,
    ) -> Any:
        """Render a canonical turn into native runtime format.

        Returns the native-format input (e.g., OpenAI-compatible messages,
        Hermes prompt format, OpenCode task format).
        """
        ...

    @abstractmethod
    async def run_turn(
        self,
        session: SessionHandle,
        turn: AgentTurn,
    ) -> AsyncIterator[HarnessEvent]:
        """Execute a turn on the runtime and yield normalized events.

        Yields HarnessEvent instances for each step of execution.
        The final event is always type="final" with the AgentResult.
        """
        ...

    @abstractmethod
    async def destroy_session(self, session: SessionHandle) -> None:
        """Destroy a session on the runtime."""
        ...

    # ─── Optional interface methods ───────────────────────────────────────

    async def approve(
        self,
        session: SessionHandle,
        request_id: str,
        decision: str,  # "allow" | "deny"
    ) -> None:
        """Approve or deny a pending approval request."""
        raise NotImplementedError(f"{self.runtime} does not support approve()")

    async def checkpoint(
        self,
        session: SessionHandle,
    ) -> SessionCheckpoint:
        """Create a checkpoint of the session state."""
        raise NotImplementedError(f"{self.runtime} does not support checkpoint()")

    async def restore(
        self,
        checkpoint: SessionCheckpoint,
    ) -> SessionHandle:
        """Restore a session from a checkpoint."""
        raise NotImplementedError(f"{self.runtime} does not support restore()")


class DriverRegistry:
    """Registry of available runtime drivers."""

    def __init__(self):
        self._drivers: Dict[RuntimeId, UniversalHarnessDriver] = {}

    def register(self, driver: UniversalHarnessDriver) -> None:
        """Register a driver for its runtime."""
        self._drivers[driver.runtime] = driver

    def get(self, runtime: RuntimeId) -> Optional[UniversalHarnessDriver]:
        """Get a driver by runtime ID."""
        return self._drivers.get(runtime)

    def list(self) -> List[RuntimeId]:
        """List all registered runtimes."""
        return list(self._drivers.keys())

    def remove(self, runtime: RuntimeId) -> None:
        """Remove a driver from the registry."""
        self._drivers.pop(runtime, None)

    @property
    def count(self) -> int:
        return len(self._drivers)
