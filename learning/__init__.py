"""Learning systems for the MetaHarness.

Four levels of learning:
1. Observational profiling — records input/output patterns to update capability graph
2. Adapter strategy selection — measures which rendering strategies work best
3. Adapter proposal generation — generates adapter changes from failure traces
4. Gated evolution — all changes pass through candidate→tested→canary→stable→deprecated
"""

from metaharness.learning.trajectory_recorder import TrajectoryRecorder
from metaharness.learning.capability_profiler import CapabilityProfiler
from metaharness.learning.failure_clustering import FailureClusterer, FailureSignature
from metaharness.learning.strategy_selector import StrategySelector, StrategyRecord
from metaharness.learning.adapter_proposer import AdapterProposer, AdapterProposal

__all__ = [
    "TrajectoryRecorder",
    "CapabilityProfiler",
    "FailureClusterer",
    "FailureSignature",
    "StrategySelector",
    "StrategyRecord",
    "AdapterProposer",
    "AdapterProposal",
]
