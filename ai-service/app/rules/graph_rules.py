"""Deterministic NetworkX-based financial graph rule engine.

Detects canonical money-muling structures using ``networkx.MultiDiGraph``:
1. Simple directed cycles (3 to 5 distinct accounts, without shared-visited bugs).
2. Time-windowed fan-in (multiple distinct senders -> hub within ``fan_window_hours``).
3. Time-windowed fan-out (hub -> multiple distinct receivers within ``fan_window_hours``).
4. Amount-and-time-aware rapid pass-through (inbound followed closely by comparable outbound).
5. Layered chains (multi-hop pass-through chains of 3 to 7 hops by default).
6. High-velocity outbound bursts (count or aggregate amount within ``high_velocity_window_hours``).

Default thresholds match ``backend/src/services/csv-analysis.ts`` (``PATTERN_THRESHOLDS``)
so batch CSV analysis and live/Python rule evaluation share exact behavioral parity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import networkx as nx


def _parse_iso_timestamp(value: Any) -> Tuple[datetime, str]:
    """Parse an ISO timestamp string or datetime into UTC-aware datetime and normalized ISO text."""
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc)
        return dt_utc, dt_utc.isoformat()
    raw = str(value or "").strip()
    if not raw:
        dt_utc = datetime.now(timezone.utc)
        return dt_utc, dt_utc.isoformat()
    normalized = raw.replace("Z", "+00:00").replace(" ", "T", 1) if " " in raw and "T" not in raw else raw.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc)
        return dt_utc, dt_utc.isoformat()
    except ValueError:
        dt_utc = datetime.now(timezone.utc)
        return dt_utc, dt_utc.isoformat()


def _finding_id(pattern: str, edge_ids: Sequence[str], account_ids: Sequence[str]) -> str:
    identity = f"{pattern}|{'>'.join(account_ids)}|{'|'.join(sorted(edge_ids))}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"{pattern}-{digest}"


@dataclass(frozen=True)
class RuleConfig:
    cycle_min_accounts: int = 3
    cycle_max_accounts: int = 5
    cycle_max_findings: int = 200
    cycle_search_steps: int = 1_000_000
    fan_window_hours: float = 72.0
    fan_counterparty_threshold: int = 10
    pass_through_window_hours: float = 24.0
    pass_through_amount_tolerance: float = 0.20
    pass_through_comparisons: int = 1_000_000
    layered_chain_min_hops: int = 3
    layered_chain_max_hops: int = 7
    high_velocity_window_hours: float = 1.0
    high_velocity_tx_threshold: int = 20
    high_velocity_amount_threshold: float = 100_000.0
    max_findings: int = 500


@dataclass
class RuleFinding:
    id: str
    pattern: str
    severity: str
    description: str
    account_ids: List[str]
    edge_ids: List[str]
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "pattern": self.pattern,
            "severity": self.severity,
            "description": self.description,
            "accountIds": list(self.account_ids),
            "edgeIds": list(self.edge_ids),
            "evidence": dict(self.evidence),
        }


@dataclass
class AccountRuleStats:
    account_id: str
    in_degree: int = 0
    out_degree: int = 0
    cycle_count: int = 0
    max_chain_length: int = 0
    pass_through_count: int = 0
    pass_through_ratio: float = 0.0
    fan_in_max_counterparties: int = 0
    fan_in_score: float = 0.0
    fan_out_max_counterparties: int = 0
    fan_out_score: float = 0.0
    high_velocity_flag: int = 0
    pattern_ids: List[str] = field(default_factory=list)


@dataclass
class EdgeRuleStats:
    transaction_id: str
    in_cycle: int = 0
    in_fan_in: int = 0
    in_fan_out: int = 0
    in_pass_through: int = 0
    in_layered_chain: int = 0
    chain_hop_depth: int = 0
    in_high_velocity: int = 0
    pattern_ids: List[str] = field(default_factory=list)


@dataclass
class RuleAnalysisResult:
    findings: List[RuleFinding]
    detected_topologies: List[str]
    warnings: List[str]
    rule_score: float
    account_stats: Dict[str, AccountRuleStats]
    edge_stats: Dict[str, EdgeRuleStats]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "findings": [f.to_dict() for f in self.findings],
            "detected_topologies": list(self.detected_topologies),
            "warnings": list(self.warnings),
            "rule_score": float(self.rule_score),
        }


class GraphRuleEngine:
    """NetworkX-backed deterministic rule detector with full cycle DFS correctness."""

    def __init__(self, config: Optional[RuleConfig] = None):
        self.config = config or RuleConfig()

    @staticmethod
    def build_networkx_graph(transactions: Iterable[Dict[str, Any]]) -> Tuple[nx.MultiDiGraph, List[Dict[str, Any]]]:
        """Build a deterministic MultiDiGraph preserving parallel edges."""
        normalized: List[Dict[str, Any]] = []
        for idx, raw in enumerate(transactions):
            src = str(raw.get("senderAccountId") or raw.get("sender_id") or raw.get("source") or "").strip()
            dst = str(raw.get("receiverAccountId") or raw.get("receiver_id") or raw.get("target") or "").strip()
            if not src or not dst:
                continue
            tx_id = str(
                raw.get("transactionId")
                or raw.get("transaction_id")
                or raw.get("id")
                or f"{src}_{dst}_{idx}"
            )
            amt = float(raw.get("amount") or 0.0)
            if amt <= 0.0:
                continue
            ts_dt, ts_iso = _parse_iso_timestamp(
                raw.get("timestamp") or raw.get("occurred_at") or raw.get("ts_iso") or raw.get("ts_dt")
            )
            ts_ms = ts_dt.timestamp() * 1000.0
            normalized.append(
                {
                    "id": tx_id,
                    "source": src,
                    "target": dst,
                    "amount": amt,
                    "ts_dt": ts_dt,
                    "ts_iso": ts_iso,
                    "ts_ms": ts_ms,
                    "channel": str(raw.get("channel") or "online"),
                }
            )

        normalized.sort(key=lambda e: (e["ts_iso"], e["id"]))
        graph = nx.MultiDiGraph()
        for edge in normalized:
            graph.add_node(edge["source"])
            graph.add_node(edge["target"])
            graph.add_edge(edge["source"], edge["target"], key=edge["id"], **edge)
        return graph, normalized

    def analyze(self, transactions: Iterable[Dict[str, Any]]) -> RuleAnalysisResult:
        """Run all deterministic money-muling rules over a transaction graph."""
        cfg = self.config
        graph, edges = self.build_networkx_graph(transactions)

        findings: List[RuleFinding] = []
        warnings: List[str] = []

        account_stats: Dict[str, AccountRuleStats] = {}
        edge_stats: Dict[str, EdgeRuleStats] = {}
        for node_id in sorted(graph.nodes()):
            account_stats[node_id] = AccountRuleStats(
                account_id=str(node_id),
                in_degree=int(graph.in_degree(node_id)),
                out_degree=int(graph.out_degree(node_id)),
            )
        for edge in edges:
            edge_stats[edge["id"]] = EdgeRuleStats(transaction_id=edge["id"])

        if not edges:
            return RuleAnalysisResult(
                findings=[],
                detected_topologies=[],
                warnings=[],
                rule_score=0.0,
                account_stats=account_stats,
                edge_stats=edge_stats,
            )

        def add_finding(
            pattern: str,
            severity: str,
            description: str,
            account_ids: List[str],
            edge_ids: List[str],
            evidence: Dict[str, Any],
        ) -> bool:
            if len(findings) >= cfg.max_findings:
                return False
            finding = RuleFinding(
                id=_finding_id(pattern, edge_ids, account_ids),
                pattern=pattern,
                severity=severity,
                description=description,
                account_ids=account_ids,
                edge_ids=edge_ids,
                evidence=evidence,
            )
            findings.append(finding)
            return True

        # ------------------------------------------------------------------
        # 1. Directed simple cycles (3..5 accounts) without shared-visited bug
        # ------------------------------------------------------------------
        # Build ordered adjacency per node (matching canonical smallest-start DFS)
        adj_simple: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        for u in sorted(graph.nodes()):
            out_data = [data for _, _, data in graph.out_edges(u, data=True)]
            out_data.sort(key=lambda e: (e["target"], e["ts_iso"], e["id"]))
            # Keep directed parallel edges in deterministic order per target
            adj_simple[u] = [(e["target"], e) for e in out_data]

        cycle_steps = 0
        cycle_truncated = False
        cycle_keys = set()
        max_cycle_findings = min(cfg.max_findings, cfg.cycle_max_findings)

        for start in sorted(graph.nodes()):
            if cycle_truncated or len(findings) >= max_cycle_findings:
                break
            path_accounts: List[str] = [start]
            on_path = {start}
            path_edges: List[Dict[str, Any]] = []

            def walk(current: str) -> None:
                nonlocal cycle_steps, cycle_truncated
                if len(findings) >= max_cycle_findings:
                    return
                seen_targets_here = set()
                for nxt, edge in adj_simple.get(current, []):
                    cycle_steps += 1
                    if cycle_steps > cfg.cycle_search_steps:
                        cycle_truncated = True
                        return
                    if nxt == start and len(path_accounts) >= cfg.cycle_min_accounts:
                        key = ">".join(path_accounts)
                        if key not in cycle_keys:
                            cycle_keys.add(key)
                            cyc_accounts = list(path_accounts)
                            cyc_edges = list(path_edges) + [edge]
                            cyc_edge_ids = [item["id"] for item in cyc_edges]
                            added = add_finding(
                                pattern="cycle",
                                severity="high",
                                description=f"Circular routing was found across {len(cyc_accounts)} distinct accounts.",
                                account_ids=cyc_accounts,
                                edge_ids=cyc_edge_ids,
                                evidence={
                                    "cycleLength": len(cyc_accounts),
                                    "orderedAccounts": cyc_accounts + [start],
                                    "transactions": [
                                        {
                                            "transactionId": item["id"],
                                            "amount": item["amount"],
                                            "timestamp": item["ts_iso"],
                                        }
                                        for item in cyc_edges
                                    ],
                                },
                            )
                            if added:
                                for acc_id in cyc_accounts:
                                    account_stats[acc_id].cycle_count += 1
                                for eid in cyc_edge_ids:
                                    edge_stats[eid].in_cycle = 1
                        continue

                    if (
                        nxt in seen_targets_here
                        or nxt < start
                        or nxt in on_path
                        or len(path_accounts) >= cfg.cycle_max_accounts
                    ):
                        continue
                    seen_targets_here.add(nxt)
                    on_path.add(nxt)
                    path_accounts.append(nxt)
                    path_edges.append(edge)
                    walk(nxt)
                    path_edges.pop()
                    path_accounts.pop()
                    on_path.remove(nxt)
                    if cycle_truncated or len(findings) >= max_cycle_findings:
                        return

            walk(start)

        if cycle_truncated:
            warnings.append("Cycle search reached its configured step limit; some cycles may not be reported.")
        elif sum(1 for f in findings if f.pattern == "cycle") >= cfg.cycle_max_findings:
            warnings.append("Cycle reporting reached its configured finding limit; additional cycles may exist.")

        # ------------------------------------------------------------------
        # 2. Time-windowed fan-in and fan-out
        # ------------------------------------------------------------------
        fan_window_ms = cfg.fan_window_hours * 3_600_000.0
        for direction in ("in", "out"):
            for account_id in sorted(graph.nodes()):
                if direction == "in":
                    items = [data for _, _, data in graph.in_edges(account_id, data=True)]
                else:
                    items = [data for _, _, data in graph.out_edges(account_id, data=True)]
                if not items:
                    continue
                items.sort(key=lambda e: (e["ts_iso"], e["id"]))

                start_idx = 0
                best_start = 0
                best_end = -1
                best_counterparties: List[str] = []
                counterparties: Dict[str, int] = {}

                for end_idx, end_edge in enumerate(items):
                    end_cp = end_edge["source"] if direction == "in" else end_edge["target"]
                    counterparties[end_cp] = counterparties.get(end_cp, 0) + 1
                    end_ms = end_edge["ts_ms"]
                    while start_idx < end_idx and (end_ms - items[start_idx]["ts_ms"]) > fan_window_ms:
                        old_edge = items[start_idx]
                        old_cp = old_edge["source"] if direction == "in" else old_edge["target"]
                        rem = counterparties.get(old_cp, 1) - 1
                        if rem <= 0:
                            counterparties.pop(old_cp, None)
                        else:
                            counterparties[old_cp] = rem
                        start_idx += 1

                    if len(counterparties) > len(best_counterparties):
                        best_start = start_idx
                        best_end = end_idx
                        best_counterparties = list(counterparties.keys())

                max_cps = len(best_counterparties)
                if direction == "in":
                    account_stats[account_id].fan_in_max_counterparties = max_cps
                    account_stats[account_id].fan_in_score = round(
                        min(1.0, max_cps / max(1, cfg.fan_counterparty_threshold)), 4
                    )
                else:
                    account_stats[account_id].fan_out_max_counterparties = max_cps
                    account_stats[account_id].fan_out_score = round(
                        min(1.0, max_cps / max(1, cfg.fan_counterparty_threshold)), 4
                    )

                if max_cps < cfg.fan_counterparty_threshold:
                    continue

                best_edges = items[best_start : best_end + 1]
                pattern = "fan-in" if direction == "in" else "fan-out"
                desc = (
                    f"This account received funds from {max_cps} distinct senders within {cfg.fan_window_hours:g} hours."
                    if direction == "in"
                    else f"This account sent funds to {max_cps} distinct receivers within {cfg.fan_window_hours:g} hours."
                )
                fan_edge_ids = [e["id"] for e in best_edges]
                added = add_finding(
                    pattern=pattern,
                    severity="high",
                    description=desc,
                    account_ids=[account_id] + sorted(best_counterparties),
                    edge_ids=fan_edge_ids,
                    evidence={
                        "distinctCounterparties": max_cps,
                        "transferCount": len(best_edges),
                        "windowHours": cfg.fan_window_hours,
                        "startsAt": best_edges[0]["ts_iso"],
                        "endsAt": best_edges[-1]["ts_iso"],
                    },
                )
                if added:
                    for eid in fan_edge_ids:
                        if direction == "in":
                            edge_stats[eid].in_fan_in = 1
                        else:
                            edge_stats[eid].in_fan_out = 1

        # ------------------------------------------------------------------
        # 3. Amount-and-time-aware rapid pass-through
        # ------------------------------------------------------------------
        pass_window_ms = cfg.pass_through_window_hours * 3_600_000.0
        tolerance = cfg.pass_through_amount_tolerance
        pass_pairs: Dict[str, List[Dict[str, Any]]] = {}
        edge_by_id: Dict[str, Dict[str, Any]] = {e["id"]: e for e in edges}
        pass_comparisons = 0
        pass_truncated = False

        for account_id in sorted(graph.nodes()):
            received = sorted(
                (data for _, _, data in graph.in_edges(account_id, data=True)),
                key=lambda e: (e["ts_iso"], e["id"]),
            )
            sent = sorted(
                (data for _, _, data in graph.out_edges(account_id, data=True)),
                key=lambda e: (e["ts_iso"], e["id"]),
            )
            if not received or not sent:
                continue

            first_possible = 0
            matched_in_ids = set()
            matched_out_ids = set()
            first_pair: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None

            for in_edge in received:
                in_ms = in_edge["ts_ms"]
                while first_possible < len(sent) and sent[first_possible]["ts_ms"] < in_ms:
                    first_possible += 1
                for idx in range(first_possible, len(sent)):
                    out_edge = sent[idx]
                    age_ms = out_edge["ts_ms"] - in_ms
                    if age_ms > pass_window_ms:
                        break
                    pass_comparisons += 1
                    if pass_comparisons > cfg.pass_through_comparisons:
                        pass_truncated = True
                        break
                    ratio = out_edge["amount"] / in_edge["amount"]
                    if abs(ratio - 1.0) > tolerance:
                        continue
                    pass_pairs.setdefault(in_edge["id"], []).append(out_edge)
                    matched_in_ids.add(in_edge["id"])
                    matched_out_ids.add(out_edge["id"])
                    edge_stats[in_edge["id"]].in_pass_through = 1
                    edge_stats[out_edge["id"]].in_pass_through = 1
                    if first_pair is None:
                        first_pair = (in_edge, out_edge)
                    if len(findings) >= cfg.max_findings:
                        break
                if pass_truncated or len(findings) >= cfg.max_findings:
                    break

            st = account_stats[account_id]
            if matched_in_ids:
                st.pass_through_count = len(matched_in_ids)
                denom = max(1, min(len(received), len(sent)))
                st.pass_through_ratio = round(min(1.0, len(matched_in_ids) / denom), 4)

            if first_pair is not None and len(findings) < cfg.max_findings:
                in_edge, out_edge = first_pair
                add_finding(
                    pattern="rapid-pass-through",
                    severity="medium",
                    description=f"Funds were forwarded by {account_id} within {cfg.pass_through_window_hours:g} hours at a comparable amount.",
                    account_ids=[in_edge["source"], account_id, out_edge["target"]],
                    edge_ids=[in_edge["id"], out_edge["id"]],
                    evidence={
                        "accountId": account_id,
                        "receivedAmount": in_edge["amount"],
                        "forwardedAmount": out_edge["amount"],
                        "amountDifferencePercent": round(abs(out_edge["amount"] / in_edge["amount"] - 1.0) * 1000.0) / 10.0,
                        "elapsedMinutes": round((out_edge["ts_ms"] - in_edge["ts_ms"]) / 60_000.0),
                        "windowHours": cfg.pass_through_window_hours,
                        "amountTolerancePercent": tolerance * 100.0,
                    },
                )

        if pass_truncated:
            warnings.append("Pass-through matching reached its configured comparison limit; some matches may not be reported.")

        # ------------------------------------------------------------------
        # 4. Layered chains along validated pass-through paths (3..7 hops)
        # ------------------------------------------------------------------
        chain_steps = 0
        chain_truncated = False
        chain_keys = set()

        def follow_chain(chain: List[Dict[str, Any]], visited: set[str]) -> None:
            nonlocal chain_steps, chain_truncated
            if len(chain) >= cfg.layered_chain_min_hops:
                nodes = [chain[0]["source"]] + [e["target"] for e in chain]
                key = ">".join(nodes)
                if key not in chain_keys:
                    chain_keys.add(key)
                    chain_eids = [e["id"] for e in chain]
                    added = add_finding(
                        pattern="layered-chain",
                        severity="high",
                        description=f"A {len(chain)}-hop route contains intermediary accounts with comparable, time-near pass-through transfers.",
                        account_ids=nodes,
                        edge_ids=chain_eids,
                        evidence={
                            "hopCount": len(chain),
                            "intermediaryAccounts": nodes[1:-1],
                            "passThroughWindowHours": cfg.pass_through_window_hours,
                            "amountTolerancePercent": tolerance * 100.0,
                        },
                    )
                    if added:
                        hops = len(chain)
                        for acc_id in nodes:
                            if hops > account_stats[acc_id].max_chain_length:
                                account_stats[acc_id].max_chain_length = hops
                        for eid in chain_eids:
                            edge_stats[eid].in_layered_chain = 1
                            if hops > edge_stats[eid].chain_hop_depth:
                                edge_stats[eid].chain_hop_depth = hops

            if len(chain) >= cfg.layered_chain_max_hops or len(findings) >= cfg.max_findings:
                return
            last = chain[-1]
            for nxt in pass_pairs.get(last["id"], []):
                chain_steps += 1
                if chain_steps > cfg.cycle_search_steps:
                    chain_truncated = True
                    return
                if nxt["target"] in visited:
                    continue
                visited.add(nxt["target"])
                chain.append(nxt)
                follow_chain(chain, visited)
                chain.pop()
                visited.remove(nxt["target"])
                if chain_truncated or len(findings) >= cfg.max_findings:
                    return

        for first_id, matches in pass_pairs.items():
            first = edge_by_id.get(first_id)
            if first is None:
                continue
            for second in matches:
                if len(findings) >= cfg.max_findings or chain_truncated:
                    break
                init_visited = {first["source"], first["target"], second["target"]}
                follow_chain([first, second], init_visited)

        if chain_truncated:
            warnings.append("Layered-chain search reached its configured step limit; some routes may not be reported.")

        # ------------------------------------------------------------------
        # 5. High velocity bursts
        # ------------------------------------------------------------------
        velocity_window_ms = cfg.high_velocity_window_hours * 3_600_000.0
        for account_id in sorted(graph.nodes()):
            items = sorted(
                (data for _, _, data in graph.out_edges(account_id, data=True)),
                key=lambda e: (e["ts_iso"], e["id"]),
            )
            if not items:
                continue
            left = 0
            best_start = 0
            best_end = -1
            best_amount = 0.0
            best_signal = 0.0
            current_amount = 0.0
            for right, right_edge in enumerate(items):
                current_amount += right_edge["amount"]
                while left < right and (right_edge["ts_ms"] - items[left]["ts_ms"]) > velocity_window_ms:
                    current_amount -= items[left]["amount"]
                    left += 1
                signal = max(
                    (right - left + 1) / cfg.high_velocity_tx_threshold,
                    current_amount / cfg.high_velocity_amount_threshold,
                )
                if signal > best_signal:
                    best_start = left
                    best_end = right
                    best_amount = current_amount
                    best_signal = signal

            if best_end < best_start:
                continue
            selected = items[best_start : best_end + 1]
            if len(selected) < cfg.high_velocity_tx_threshold and best_amount < cfg.high_velocity_amount_threshold:
                continue
            account_stats[account_id].high_velocity_flag = 1
            receivers = sorted({e["target"] for e in selected})
            hv_eids = [e["id"] for e in selected]
            added = add_finding(
                pattern="high-velocity",
                severity="medium",
                description=f"{account_id} sent {len(selected)} transfers totaling {best_amount:.2f} within {cfg.high_velocity_window_hours:g} hour(s).",
                account_ids=[account_id] + receivers,
                edge_ids=hv_eids,
                evidence={
                    "transferCount": len(selected),
                    "aggregateAmount": round(best_amount * 100.0) / 100.0,
                    "windowHours": cfg.high_velocity_window_hours,
                    "thresholds": {
                        "transactionCount": cfg.high_velocity_tx_threshold,
                        "aggregateAmount": cfg.high_velocity_amount_threshold,
                    },
                },
            )
            if added:
                for eid in hv_eids:
                    edge_stats[eid].in_high_velocity = 1

        if len(findings) >= cfg.max_findings:
            warnings.append("Pattern reporting reached its configured finding limit; additional findings may exist.")

        for finding in findings:
            for acc_id in finding.account_ids:
                if acc_id in account_stats:
                    account_stats[acc_id].pattern_ids.append(finding.id)
            for eid in finding.edge_ids:
                if eid in edge_stats:
                    edge_stats[eid].pattern_ids.append(finding.id)

        detected_topologies = sorted({f.pattern for f in findings})
        rule_score = self._compute_heuristic_score(findings)

        return RuleAnalysisResult(
            findings=findings,
            detected_topologies=detected_topologies,
            warnings=warnings,
            rule_score=rule_score,
            account_stats=account_stats,
            edge_stats=edge_stats,
        )

    @staticmethod
    def _compute_heuristic_score(findings: Sequence[RuleFinding]) -> float:
        """Compute deterministic rule risk score (0-100) from triggered pattern severities."""
        if not findings:
            return 0.0
        pattern_weights = {
            "cycle": 45.0,
            "layered-chain": 42.0,
            "fan-in": 38.0,
            "fan-out": 38.0,
            "rapid-pass-through": 28.0,
            "high-velocity": 22.0,
        }
        seen_patterns = {f.pattern for f in findings}
        base = sum(pattern_weights.get(p, 20.0) for p in seen_patterns)
        # Small bounded bonus for multiplicity of findings without saturating from one rule alone
        multiplicity_bonus = min(15.0, max(0, len(findings) - len(seen_patterns)) * 3.0)
        return round(min(100.0, base + multiplicity_bonus), 1)


def analyze_graph_transactions(
    transactions: Iterable[Dict[str, Any]],
    config: Optional[RuleConfig] = None,
) -> RuleAnalysisResult:
    """Convenience wrapper running ``GraphRuleEngine`` with default or custom ``RuleConfig``."""
    return GraphRuleEngine(config=config).analyze(transactions)
