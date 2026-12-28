"""HVG-SkillGate & Tri-Stack: Continual Residual Skill Learning for Frozen Foundation Models."""
from .gate import ConsolidationEvent, DecisionResult, GateConfig, HierarchicalSkillGate
from .tristack import TriStackConfig, TriStackDecision, TriStackSkillBank

__all__ = [
    "ConsolidationEvent",
    "DecisionResult",
    "GateConfig",
    "HierarchicalSkillGate",
    "TriStackConfig",
    "TriStackDecision",
    "TriStackSkillBank",
]
__version__ = "2.0.0"
