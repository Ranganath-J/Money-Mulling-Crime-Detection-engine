import time
from fastapi import APIRouter
from ..features.graph_features import compute_subgraph_feature_bundle
from ..rules.graph_rules import RuleConfig
from ..schemas.rules import RuleAnalyzeRequest, RuleAnalyzeResponse, RuleFindingPayload

router = APIRouter(prefix="/rules", tags=["Rules"])


@router.post("/analyze", response_model=RuleAnalyzeResponse)
def analyze_rules(req: RuleAnalyzeRequest) -> RuleAnalyzeResponse:
    """Run deterministic NetworkX money-muling rules and structural feature extraction."""
    start = time.perf_counter()
    cfg = None
    if req.thresholds is not None:
        t = req.thresholds
        cfg = RuleConfig(
            cycle_min_accounts=t.cycle_min_accounts,
            cycle_max_accounts=t.cycle_max_accounts,
            fan_window_hours=t.fan_window_hours,
            fan_counterparty_threshold=t.fan_counterparty_threshold,
            pass_through_window_hours=t.pass_through_window_hours,
            pass_through_amount_tolerance=t.pass_through_amount_tolerance,
            layered_chain_min_hops=t.layered_chain_min_hops,
            layered_chain_max_hops=t.layered_chain_max_hops,
            high_velocity_window_hours=t.high_velocity_window_hours,
            high_velocity_tx_threshold=t.high_velocity_tx_threshold,
            high_velocity_amount_threshold=t.high_velocity_amount_threshold,
        )

    bundle = compute_subgraph_feature_bundle(
        nodes=[n.model_dump() for n in req.nodes],
        edges=[e.model_dump() for e in req.edges],
        rule_config=cfg,
    )
    rule_result = bundle["rule_result"]
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    return RuleAnalyzeResponse(
        status="available",
        rule_score=rule_result.rule_score,
        detected_topologies=rule_result.detected_topologies,
        findings=[RuleFindingPayload(**f.to_dict()) for f in rule_result.findings],
        warnings=rule_result.warnings,
        hetero_counts=bundle["hetero_counts"],
        latency_ms=elapsed_ms,
    )
