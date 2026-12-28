"""HVG-SkillGate: Validation-Gated Residual Learning for Frozen Foundation Models."""
from .gate import ConsolidationEvent, DecisionResult, GateConfig, HierarchicalSkillGate

__all__ = [
    "ConsolidationEvent",
    "DecisionResult",
    "GateConfig",
    "HierarchicalSkillGate",
]
__version__ = "1.0.0"
