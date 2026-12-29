"""Pydantic v2 data contracts for TruthMeter-MM."""

from __future__ import annotations

from typing import Any, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

Modality = Literal["text", "table", "equation", "figure", "chart"]
SplitName = Literal["tune", "cal", "test"]
AbstentionCause = Literal[
    "Insufficient Evidence",
    "Conflicting Evidence",
    "High Reasoning Uncertainty",
]


class EvidenceItem(BaseModel):
    """Single retrieved evidence unit (text, table, equation, figure, or chart)."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    text: str
    modality: Modality = "text"
    retrieval_score: float = 0.0
    image_path: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QuerySample(BaseModel):
    """Canonical benchmark query record across all 4+1 TruthMeter-MM datasets."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    dataset: str
    question: str
    ground_truth_answers: list[str] = Field(default_factory=list)
    is_unanswerable: bool = False
    group: str = "EN"
    evidence: list[EvidenceItem] = Field(default_factory=list)
    image_path: Optional[str] = None
    perturbation: str = "clean"
    split: Optional[SplitName] = None
    seed: Optional[int] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GenerationRecord(BaseModel):
    """Cached raw model generation, retrieval, NLI, token, and latency record."""

    model_config = ConfigDict(extra="forbid")

    cache_key: str
    dataset: str
    split: SplitName
    model: str
    query_id: str
    seed: int
    perturbation: str = "clean"
    group: str = "EN"
    draft_answer: str = ""
    sampled_answers: list[str] = Field(default_factory=list)
    retrieval_scores: list[float] = Field(default_factory=list)
    entailment_probs: list[float] = Field(default_factory=list)
    pair_contradiction_probs: list[dict[str, Any]] = Field(default_factory=list)
    semantic_cluster_ids: list[int] = Field(default_factory=list)
    verbalized_confidence: Optional[float] = None
    p_true: Optional[float] = None
    mean_logprob: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    stage2_tokens: int = 0
    stage2_latency_ms: float = 0.0
    is_correct: Optional[bool] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RiskBreakdown(BaseModel):
    """Decomposed 3-axis risk and cascade execution trace for a single query."""

    model_config = ConfigDict(extra="forbid")

    r_suff: float = Field(ge=0.0, le=1.0)
    r_conf: float = Field(ge=0.0, le=1.0)
    r_unc: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    s1_proxy: float = Field(ge=0.0, le=1.0)
    u_score: float = Field(ge=0.0, le=1.0)
    escalated: bool
    stage_reached: Literal[1, 2]
    conflict_pair: Optional[Tuple[str, str]] = None


class AbstentionDecision(BaseModel):
    """Final conformal abstention decision with optional diagnostic cause."""

    model_config = ConfigDict(extra="forbid")

    query_id: str
    group: str
    u_score: float
    threshold: float
    abstain: bool
    cause: Optional[AbstentionCause] = None
    risk: RiskBreakdown
