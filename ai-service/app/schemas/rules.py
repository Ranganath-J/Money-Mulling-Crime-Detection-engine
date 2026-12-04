from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field
from .gnn import GraphEdgePayload, GraphNodePayload


class RuleThresholdConfigPayload(BaseModel):
    cycle_min_accounts: int = Field(default=3, ge=3, le=10)
    cycle_max_accounts: int = Field(default=5, ge=3, le=10)
    fan_window_hours: float = Field(default=72.0, gt=0.0, le=8760.0)
    fan_counterparty_threshold: int = Field(default=10, ge=2, le=10000)
    pass_through_window_hours: float = Field(default=24.0, gt=0.0, le=8760.0)
    pass_through_amount_tolerance: float = Field(default=0.20, ge=0.0, le=1.0)
    layered_chain_min_hops: int = Field(default=3, ge=2, le=10)
    layered_chain_max_hops: int = Field(default=7, ge=2, le=12)
    high_velocity_window_hours: float = Field(default=1.0, gt=0.0, le=168.0)
    high_velocity_tx_threshold: int = Field(default=20, ge=2, le=50000)
    high_velocity_amount_threshold: float = Field(default=100_000.0, gt=0.0)

    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class RuleAnalyzeRequest(BaseModel):
    target_transaction_id: Optional[str] = Field(default=None, alias="targetTransactionId")
    nodes: List[GraphNodePayload] = Field(default_factory=list, max_length=5000)
    edges: List[GraphEdgePayload] = Field(default_factory=list, max_length=20000)
    thresholds: Optional[RuleThresholdConfigPayload] = None

    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class RuleFindingPayload(BaseModel):
    id: str
    pattern: str
    severity: str
    description: str
    accountIds: List[str]
    edgeIds: List[str]
    evidence: Dict[str, Any] = Field(default_factory=dict)


class RuleAnalyzeResponse(BaseModel):
    status: str
    rule_score: float = Field(..., ge=0.0, le=100.0)
    detected_topologies: List[str] = Field(default_factory=list)
    findings: List[RuleFindingPayload] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    hetero_counts: Dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0
