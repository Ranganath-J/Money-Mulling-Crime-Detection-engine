"""Dynamic heterogeneous graph builder and graph feature pipeline.

Supports:
- Node types: ``account`` (ACC_*), ``customer`` (CUST_*), ``merchant`` (MER_*), ``device`` (DEV_*).
- Edge types: ``TRANSFER`` (account -> account), ``PAYS`` (account -> merchant),
  ``OWNS`` (customer -> account), ``USES`` (account -> device).
- Incremental edge/transaction ingestion updating local neighborhood statistics in O(1) amortized time.
- Configurable k-hop (default k=3) bidirectional ego-subgraph retrieval with time-window and
  degree/size caps and explicit truncation logging.
- Leakage-free structural + kinematic node and edge feature extraction shared identically between
  offline training/evaluation and real-time inference.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import networkx as nx
import numpy as np

from ..logging import logger
from ..rules.graph_rules import (
    GraphRuleEngine,
    RuleAnalysisResult,
    RuleConfig,
    _parse_iso_timestamp,
)
from .feature_extractor import CHANNEL_MAPPING


ACCOUNT_GRAPH_FEATURE_NAMES: Tuple[str, ...] = (
    "log1p_inflow_sum",
    "log1p_outflow_sum",
    "in_degree",
    "out_degree",
    "unique_in_counterparties",
    "unique_out_counterparties",
    "turnover_ratio",
    "net_flow_ratio",
    "shared_device_count",
    "linked_account_count",
    "merchant_payment_count",
    "cycle_membership_count",
    "max_chain_length",
    "pass_through_ratio",
    "fan_in_score",
    "fan_out_score",
    "high_velocity_flag",
)

# Strictly causal transfer-graph + kinematic inputs consumed by MultiLevelPyGGNN
# (Excludes rule flags to avoid circularity and excludes split-wide static OWNS/USES/PAYS counts to avoid future leakage & train/live skew)
GNN_NODE_FEATURE_NAMES: Tuple[str, ...] = ACCOUNT_GRAPH_FEATURE_NAMES[:8]

EDGE_GRAPH_FEATURE_NAMES: Tuple[str, ...] = (
    "log1p_amount",
    "hour_of_day",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "sender_recent_velocity_1h",
    "time_since_prev_tx_hours",
    "amount_to_sender_avg_ratio",
    "channel_code",
    "in_cycle_flag",
    "in_pass_through_flag",
    "chain_hop_depth",
    "in_fan_pattern_flag",
)

GNN_EDGE_FEATURE_NAMES: Tuple[str, ...] = EDGE_GRAPH_FEATURE_NAMES[:10]


@dataclass
class SubgraphExtractionResult:
    """Ego-subgraph and heterogeneous entity slice around seed accounts."""

    seed_nodes: List[str]
    k_hops: int
    account_nodes: List[str]
    customer_nodes: List[str]
    merchant_nodes: List[str]
    device_nodes: List[str]
    transfer_edges: List[Dict[str, Any]]
    owns_edges: List[Tuple[str, str]]
    uses_edges: List[Tuple[str, str]]
    pays_edges: List[Dict[str, Any]]
    truncated: bool = False
    truncation_reasons: List[str] = field(default_factory=list)


@dataclass
class _AccountState:
    account_id: str
    inflow_sum: float = 0.0
    outflow_sum: float = 0.0
    in_degree: int = 0
    out_degree: int = 0
    in_counterparties: Set[str] = field(default_factory=set)
    out_counterparties: Set[str] = field(default_factory=set)
    out_timestamps_ms: List[float] = field(default_factory=list)
    out_amounts: List[float] = field(default_factory=list)
    customers: Set[str] = field(default_factory=set)
    devices: Set[str] = field(default_factory=set)
    merchants: Set[str] = field(default_factory=set)
    merchant_tx_count: int = 0
    cached_risk_score: Optional[float] = None


class DynamicHeteroGraphBuilder:
    """Maintains an incremental heterogeneous financial graph with k-hop extraction."""

    def __init__(self, rule_config: Optional[RuleConfig] = None):
        self.rule_engine = GraphRuleEngine(config=rule_config)
        self.transfer_graph = nx.MultiDiGraph()
        self.accounts: Dict[str, _AccountState] = {}
        self.customers: Dict[str, Set[str]] = {}  # customer_id -> {account_id}
        self.devices: Dict[str, Set[str]] = {}    # device_id -> {account_id}
        self.merchants: Dict[str, Set[str]] = {}  # merchant_id -> {account_id}
        self.owns_edges: Set[Tuple[str, str]] = set()
        self.uses_edges: Set[Tuple[str, str]] = set()
        self.pays_edges: List[Dict[str, Any]] = []
        self._seen_tx_ids: Set[str] = set()

    def _ensure_account(self, account_id: str) -> _AccountState:
        aid = str(account_id).strip()
        if aid not in self.accounts:
            self.accounts[aid] = _AccountState(account_id=aid)
            self.transfer_graph.add_node(aid, node_type="account")
        return self.accounts[aid]

    def add_relation(
        self,
        relation: str,
        source: str,
        target: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add OWNS, USES, or PAYS heterogeneous link incrementally."""
        rel = str(relation).strip().upper()
        src = str(source).strip()
        dst = str(target).strip()
        if not src or not dst:
            return
        if rel == "OWNS":
            self.owns_edges.add((src, dst))
            self.customers.setdefault(src, set()).add(dst)
            self._ensure_account(dst).customers.add(src)
        elif rel == "USES":
            self.uses_edges.add((src, dst))
            self.devices.setdefault(dst, set()).add(src)
            self._ensure_account(src).devices.add(dst)
        elif rel == "PAYS":
            self.merchants.setdefault(dst, set()).add(src)
            acc = self._ensure_account(src)
            acc.merchants.add(dst)
            acc.merchant_tx_count += 1
            rec = {"source": src, "target": dst, **(metadata or {})}
            self.pays_edges.append(rec)

    def add_transaction(self, tx: Dict[str, Any]) -> List[str]:
        """Incrementally add one transfer/payment event and return affected local account IDs.

        Idempotent on ``transaction_id`` / ``id`` when provided.
        """
        src = str(tx.get("senderAccountId") or tx.get("sender_id") or tx.get("source") or "").strip()
        dst = str(tx.get("receiverAccountId") or tx.get("receiver_id") or tx.get("target") or "").strip()
        if not src or not dst:
            return []

        tx_id = str(
            tx.get("transactionId")
            or tx.get("transaction_id")
            or tx.get("id")
            or f"{src}_{dst}_{len(self._seen_tx_ids)}"
        )
        if tx_id in self._seen_tx_ids:
            return []
        self._seen_tx_ids.add(tx_id)

        amount = float(tx.get("amount") or 0.0)
        if amount <= 0.0:
            return []
        ts_dt, ts_iso = _parse_iso_timestamp(
            tx.get("timestamp") or tx.get("occurred_at") or tx.get("ts_iso") or tx.get("ts_dt")
        )
        ts_ms = ts_dt.timestamp() * 1000.0
        channel = str(tx.get("channel") or "online").lower()
        attrs = tx.get("attributes") if isinstance(tx.get("attributes"), dict) else {}

        # Optional hetero metadata from attributes or ID prefixes
        cust_id = tx.get("customer_id") or attrs.get("customer_id")
        if cust_id:
            self.add_relation("OWNS", str(cust_id), src)
        dev_id = tx.get("device_id") or attrs.get("device_id")
        if dev_id:
            self.add_relation("USES", src, str(dev_id))
        mer_id = tx.get("merchant_id") or attrs.get("merchant_id") or (dst if dst.startswith("MER_") else None)
        if mer_id:
            self.add_relation("PAYS", src, str(mer_id), {"transaction_id": tx_id, "amount": amount, "ts_iso": ts_iso})

        src_state = self._ensure_account(src)
        dst_state = self._ensure_account(dst)
        src_state.outflow_sum += amount
        src_state.out_degree += 1
        src_state.out_counterparties.add(dst)
        src_state.out_timestamps_ms.append(ts_ms)
        src_state.out_amounts.append(amount)

        dst_state.inflow_sum += amount
        dst_state.in_degree += 1
        dst_state.in_counterparties.add(src)

        self.transfer_graph.add_edge(
            src,
            dst,
            key=tx_id,
            id=tx_id,
            transaction_id=tx_id,
            source=src,
            target=dst,
            amount=amount,
            timestamp=ts_iso,
            ts_dt=ts_dt,
            ts_iso=ts_iso,
            ts_ms=ts_ms,
            channel=channel,
            device_id=str(dev_id) if dev_id else None,
            merchant_id=str(mer_id) if mer_id else None,
        )

        # Affected 1-hop neighborhood for incremental rescoring
        affected = {src, dst}
        for u, _, _ in self.transfer_graph.in_edges(src, data=True):
            affected.add(str(u))
        for _, v, _ in self.transfer_graph.out_edges(dst, data=True):
            affected.add(str(v))
        return sorted(affected)

    def add_transactions(self, rows: Iterable[Dict[str, Any]]) -> None:
        """Bulk-ingest transactions in chronological order."""
        items = list(rows)
        items.sort(
            key=lambda r: (
                _parse_iso_timestamp(r.get("timestamp") or r.get("occurred_at"))[1],
                str(r.get("transactionId") or r.get("transaction_id") or r.get("id") or ""),
            )
        )
        for row in items:
            self.add_transaction(row)

    @classmethod
    def from_v2_split(
        cls,
        data_dir: Path,
        split: str,
        rule_config: Optional[RuleConfig] = None,
    ) -> "DynamicHeteroGraphBuilder":
        """Load one isolated split (``train``, ``val``, or ``test``) from ``data/v2/`` without cross-split leakage."""
        import pandas as pd

        builder = cls(rule_config=rule_config)
        entities_path = data_dir / "entities.json"
        relations_path = data_dir / "relations.json"
        split_csv = data_dir / f"{split}_transactions.csv"

        if entities_path.exists():
            entities = json.loads(entities_path.read_text(encoding="utf-8"))
            for acc in entities.get("accounts", []):
                if acc.get("split") != split:
                    continue
                aid = str(acc["account_id"])
                builder._ensure_account(aid)
                if acc.get("customer_id"):
                    builder.add_relation("OWNS", str(acc["customer_id"]), aid)
                if acc.get("primary_device_id"):
                    builder.add_relation("USES", aid, str(acc["primary_device_id"]))

        if relations_path.exists():
            relations = json.loads(relations_path.read_text(encoding="utf-8"))
            for rel in relations:
                if rel.get("split") != split:
                    continue
                rtype = str(rel.get("relation") or "").upper()
                if rtype in ("OWNS", "USES", "PAYS"):
                    builder.add_relation(rtype, str(rel["source"]), str(rel["target"]))

        if split_csv.exists():
            df = pd.read_csv(split_csv)
            builder.add_transactions(df.to_dict("records"))

        return builder

    def extract_k_hop_subgraph(
        self,
        seed_nodes: Sequence[str],
        k: int = 3,
        max_timestamp: Optional[Any] = None,
        time_window_hours: Optional[float] = 168.0,
        max_nodes: int = 500,
        max_edges: int = 2000,
        max_neighbors_per_hop: int = 80,
        log_truncation: bool = True,
    ) -> SubgraphExtractionResult:
        """Extract a capped k-hop (default k=3) bidirectional ego-subgraph around ``seed_nodes``."""
        seeds = [str(s).strip() for s in seed_nodes if str(s).strip()]
        if not seeds:
            return SubgraphExtractionResult([], k, [], [], [], [], [], [], [], [])

        upper_ms: Optional[float] = None
        lower_ms: Optional[float] = None
        if max_timestamp is not None:
            upper_dt, _ = _parse_iso_timestamp(max_timestamp)
            upper_ms = upper_dt.timestamp() * 1000.0
            if time_window_hours is not None and time_window_hours > 0:
                lower_ms = (upper_dt - timedelta(hours=float(time_window_hours))).timestamp() * 1000.0

        visited_accounts: Set[str] = set()
        for s in seeds:
            if s in self.transfer_graph or s in self.accounts:
                visited_accounts.add(s)
        frontier: List[str] = sorted(visited_accounts)

        collected_edges: Dict[str, Dict[str, Any]] = {}
        truncated = False
        truncation_reasons: List[str] = []

        for hop in range(max(1, int(k))):
            if not frontier:
                break
            next_candidates: Set[str] = set()
            hop_edges: List[Dict[str, Any]] = []

            for node in frontier:
                if not self.transfer_graph.has_node(node):
                    continue
                incident = list(self.transfer_graph.out_edges(node, data=True)) + list(
                    self.transfer_graph.in_edges(node, data=True)
                )
                for u, v, data in incident:
                    ts_ms = float(data.get("ts_ms") or 0.0)
                    if upper_ms is not None and ts_ms > upper_ms:
                        continue
                    if lower_ms is not None and ts_ms < lower_ms:
                        continue
                    hop_edges.append(data)

            # Prioritize most recent edges deterministically
            hop_edges.sort(key=lambda e: (-float(e.get("ts_ms") or 0.0), str(e.get("id") or "")))
            for edge in hop_edges:
                eid = str(edge["id"])
                u = str(edge["source"])
                v = str(edge["target"])
                if eid not in collected_edges:
                    if len(collected_edges) >= max_edges:
                        truncated = True
                        truncation_reasons.append(f"edge_cap_{max_edges}_at_hop_{hop + 1}")
                        break
                    collected_edges[eid] = edge
                for nb in (u, v):
                    if nb not in visited_accounts:
                        next_candidates.add(nb)

            if truncated:
                break

            ordered_next = sorted(next_candidates)
            if len(ordered_next) > max_neighbors_per_hop:
                truncated = True
                truncation_reasons.append(f"degree_cap_{max_neighbors_per_hop}_at_hop_{hop + 1}")
                ordered_next = ordered_next[:max_neighbors_per_hop]

            remaining_node_budget = max(0, max_nodes - len(visited_accounts))
            if len(ordered_next) > remaining_node_budget:
                truncated = True
                truncation_reasons.append(f"node_cap_{max_nodes}_at_hop_{hop + 1}")
                ordered_next = ordered_next[:remaining_node_budget]

            for nb in ordered_next:
                visited_accounts.add(nb)
            frontier = ordered_next

        # Ensure edges only reference sampled accounts
        transfer_list = [
            e
            for e in collected_edges.values()
            if e["source"] in visited_accounts and e["target"] in visited_accounts
        ]
        transfer_list.sort(key=lambda e: (e["ts_iso"], e["id"]))

        cust_nodes: Set[str] = set()
        dev_nodes: Set[str] = set()
        mer_nodes: Set[str] = set()
        sub_owns: List[Tuple[str, str]] = []
        sub_uses: List[Tuple[str, str]] = []
        sub_pays: List[Dict[str, Any]] = []

        for aid in sorted(visited_accounts):
            st = self.accounts.get(aid)
            if not st:
                continue
            for cid in sorted(st.customers):
                cust_nodes.add(cid)
                sub_owns.append((cid, aid))
            for did in sorted(st.devices):
                dev_nodes.add(did)
                sub_uses.append((aid, did))
            for mid in sorted(st.merchants):
                mer_nodes.add(mid)

        for p_edge in self.pays_edges:
            if p_edge["source"] in visited_accounts:
                mer_nodes.add(p_edge["target"])
                sub_pays.append(p_edge)

        if truncated and log_truncation:
            logger.warning(
                f"k-hop subgraph truncated (k={k}, seeds={seeds}, nodes={len(visited_accounts)}, edges={len(transfer_list)}): {truncation_reasons}"
            )

        return SubgraphExtractionResult(
            seed_nodes=seeds,
            k_hops=int(k),
            account_nodes=sorted(visited_accounts),
            customer_nodes=sorted(cust_nodes),
            merchant_nodes=sorted(mer_nodes),
            device_nodes=sorted(dev_nodes),
            transfer_edges=transfer_list,
            owns_edges=sub_owns,
            uses_edges=sub_uses,
            pays_edges=sub_pays,
            truncated=truncated,
            truncation_reasons=truncation_reasons,
        )


def compute_subgraph_feature_bundle(
    nodes: Sequence[Dict[str, Any]],
    edges: Sequence[Dict[str, Any]],
    owns_edges: Optional[Sequence[Tuple[str, str]]] = None,
    uses_edges: Optional[Sequence[Tuple[str, str]]] = None,
    pays_edges: Optional[Sequence[Dict[str, Any]]] = None,
    rule_config: Optional[RuleConfig] = None,
    include_rules: bool = True,
) -> Dict[str, Any]:
    """Compute leakage-free account node features, real edge kinematics, and rule annotations.

    Usable identically from both training pipelines and live ``/predict/gnn`` inference.
    """
    builder = DynamicHeteroGraphBuilder(rule_config=rule_config)
    ordered_node_ids: List[str] = []
    node_meta: Dict[str, Dict[str, Any]] = {}
    for raw_n in nodes:
        nid = str(raw_n.get("id") or "").strip()
        if not nid:
            continue
        if nid not in node_meta:
            ordered_node_ids.append(nid)
        node_meta[nid] = raw_n
        builder._ensure_account(nid)
        attrs = raw_n.get("attributes") if isinstance(raw_n.get("attributes"), dict) else {}
        if attrs.get("customer_id"):
            builder.add_relation("OWNS", str(attrs["customer_id"]), nid)
        if attrs.get("device_id"):
            builder.add_relation("USES", nid, str(attrs["device_id"]))

    for cid, aid in owns_edges or []:
        builder.add_relation("OWNS", cid, aid)
    for aid, did in uses_edges or []:
        builder.add_relation("USES", aid, did)
    for pe in pays_edges or []:
        builder.add_relation("PAYS", str(pe["source"]), str(pe["target"]), pe)

    normalized_edges: List[Dict[str, Any]] = []
    for idx, raw_e in enumerate(edges):
        src = str(raw_e.get("source") or raw_e.get("senderAccountId") or raw_e.get("sender_id") or "").strip()
        dst = str(raw_e.get("target") or raw_e.get("receiverAccountId") or raw_e.get("receiver_id") or "").strip()
        if not src or not dst:
            continue
        if src not in node_meta:
            ordered_node_ids.append(src)
            node_meta[src] = {"id": src}
        if dst not in node_meta:
            ordered_node_ids.append(dst)
            node_meta[dst] = {"id": dst}
        tx_id = str(
            raw_e.get("transaction_id")
            or raw_e.get("transactionId")
            or raw_e.get("id")
            or f"{src}_{dst}_{idx}"
        )
        amt = float(raw_e.get("amount") or 0.0)
        if amt <= 0.0:
            continue
        ts_dt, ts_iso = _parse_iso_timestamp(
            raw_e.get("timestamp") or raw_e.get("occurred_at") or raw_e.get("ts_iso") or raw_e.get("ts_dt")
        )
        edge_dict = {
            "id": tx_id,
            "transaction_id": tx_id,
            "edge_id": str(raw_e.get("id") or f"edge_{idx}"),
            "source": src,
            "target": dst,
            "amount": amt,
            "ts_dt": ts_dt,
            "ts_iso": ts_iso,
            "ts_ms": ts_dt.timestamp() * 1000.0,
            "channel": str(raw_e.get("channel") or "online").lower(),
            "attributes": raw_e.get("attributes") if isinstance(raw_e.get("attributes"), dict) else {},
        }
        normalized_edges.append(edge_dict)
        builder.add_transaction(
            {
                "id": tx_id,
                "senderAccountId": src,
                "receiverAccountId": dst,
                "amount": amt,
                "timestamp": ts_iso,
                "channel": edge_dict["channel"],
                "attributes": edge_dict["attributes"],
            }
        )

    if include_rules:
        rule_result: Optional[RuleAnalysisResult] = builder.rule_engine.analyze(
            [
                {
                    "id": e["id"],
                    "senderAccountId": e["source"],
                    "receiverAccountId": e["target"],
                    "amount": e["amount"],
                    "timestamp": e["ts_iso"],
                    "channel": e["channel"],
                }
                for e in normalized_edges
            ]
        )
    else:
        rule_result = None

    # Pre-index sender chronological history inside the subgraph for prior-only edge kinematics
    sender_history: Dict[str, List[Tuple[float, float]]] = {}
    for e in sorted(normalized_edges, key=lambda item: (item["ts_ms"], item["id"])):
        sender_history.setdefault(e["source"], []).append((e["ts_ms"], e["amount"]))

    sender_ts_only: Dict[str, List[float]] = {
        s: [p[0] for p in seq] for s, seq in sender_history.items()
    }
    sender_prefix_amt: Dict[str, List[float]] = {}
    for s, seq in sender_history.items():
        acc = 0.0
        pref = []
        for _, amt in seq:
            acc += amt
            pref.append(acc)
        sender_prefix_amt[s] = pref

    # Account feature vectors in deterministic order of `ordered_node_ids`
    node_features: List[List[float]] = []
    node_index_map: Dict[str, int] = {}
    for idx, aid in enumerate(ordered_node_ids):
        node_index_map[aid] = idx
        st = builder.accounts.get(aid) or _AccountState(account_id=aid)
        meta = node_meta.get(aid, {})
        rstat = rule_result.account_stats.get(aid) if rule_result else None

        # Fallback to explicit node aggregates only if graph edges had partial slice, taking max with observed
        inflow = max(float(st.inflow_sum), float(meta.get("inflow_sum") or 0.0))
        outflow = max(float(st.outflow_sum), float(meta.get("outflow_sum") or 0.0))
        in_deg = float(rstat.in_degree if rstat else st.in_degree)
        out_deg = float(rstat.out_degree if rstat else st.out_degree)
        if in_deg == 0.0 and meta.get("in_degree") is not None:
            in_deg = float(meta["in_degree"])
        if out_deg == 0.0 and meta.get("out_degree") is not None:
            out_deg = float(meta["out_degree"])

        uniq_in = float(len(st.in_counterparties))
        uniq_out = float(len(st.out_counterparties))
        turnover = min(10.0, outflow / (inflow + 1.0))
        net_flow_ratio = (inflow - outflow) / (inflow + outflow + 1.0)

        shared_devices = float(
            sum(1 for did in st.devices if len(builder.devices.get(did, ())) > 1)
        )
        linked_accounts_set: Set[str] = set()
        for cid in st.customers:
            linked_accounts_set.update(builder.customers.get(cid, ()))
        for did in st.devices:
            linked_accounts_set.update(builder.devices.get(did, ()))
        linked_accounts_set.discard(aid)

        node_features.append(
            [
                float(math.log1p(max(0.0, inflow))),
                float(math.log1p(max(0.0, outflow))),
                in_deg,
                out_deg,
                uniq_in,
                uniq_out,
                float(turnover),
                float(net_flow_ratio),
                shared_devices,
                float(len(linked_accounts_set)),
                float(st.merchant_tx_count),
                float(rstat.cycle_count if rstat else 0),
                float(rstat.max_chain_length if rstat else 0),
                float(rstat.pass_through_ratio if rstat else 0.0),
                float(rstat.fan_in_score if rstat else 0.0),
                float(rstat.fan_out_score if rstat else 0.0),
                float(rstat.high_velocity_flag if rstat else 0),
            ]
        )

    edge_pairs: List[List[int]] = []
    edge_features: List[List[float]] = []
    valid_edges: List[Dict[str, Any]] = []

    for e in normalized_edges:
        src = e["source"]
        dst = e["target"]
        src_idx = node_index_map.get(src)
        dst_idx = node_index_map.get(dst)
        if src_idx is None or dst_idx is None:
            continue

        amt = e["amount"]
        log_amt = float(math.log1p(max(0.0, amt)))
        dt: datetime = e["ts_dt"]
        hour = float(dt.hour)
        angle = 2.0 * math.pi * (hour / 24.0)
        hour_sin = float(math.sin(angle))
        hour_cos = float(math.cos(angle))
        dow = float(dt.weekday())
        is_weekend = 1.0 if dow >= 5.0 else 0.0

        ts_list = sender_ts_only.get(src, [])
        pref_list = sender_prefix_amt.get(src, [])
        pos = bisect_left(ts_list, e["ts_ms"])
        # Strict prior events before this edge's timestamp
        window_start = e["ts_ms"] - 3_600_000.0
        left_pos = bisect_left(ts_list, window_start, 0, pos)
        recent_vel = float(max(0, pos - left_pos))

        if pos > 0:
            delta_hours = max(0.0, (e["ts_ms"] - ts_list[pos - 1]) / 3_600_000.0)
            time_since_prev = float(min(168.0, delta_hours))
            sender_avg = pref_list[pos - 1] / float(pos)
            amt_ratio = float(min(20.0, amt / max(1.0, sender_avg)))
        else:
            time_since_prev = 168.0
            amt_ratio = 1.0

        channel_code = float(CHANNEL_MAPPING.get(e["channel"], 0))
        estat = rule_result.edge_stats.get(e["id"]) if rule_result else None

        edge_pairs.append([src_idx, dst_idx])
        edge_features.append(
            [
                log_amt,
                hour,
                hour_sin,
                hour_cos,
                dow,
                is_weekend,
                recent_vel,
                time_since_prev,
                amt_ratio,
                channel_code,
                float(estat.in_cycle if estat else 0),
                float(estat.in_pass_through if estat else 0),
                float(estat.chain_hop_depth if estat else 0),
                float(1 if estat and (estat.in_fan_in or estat.in_fan_out) else 0),
            ]
        )
        valid_edges.append(e)

    return {
        "node_ids": ordered_node_ids,
        "node_index_map": node_index_map,
        "node_features": np.asarray(node_features, dtype=np.float32) if node_features else np.zeros((0, len(ACCOUNT_GRAPH_FEATURE_NAMES)), dtype=np.float32),
        "edge_pairs": edge_pairs,
        "edge_features": np.asarray(edge_features, dtype=np.float32) if edge_features else np.zeros((0, len(EDGE_GRAPH_FEATURE_NAMES)), dtype=np.float32),
        "valid_edges": valid_edges,
        "rule_result": rule_result,
        "hetero_counts": {
            "accounts": len(builder.accounts),
            "customers": len(builder.customers),
            "merchants": len(builder.merchants),
            "devices": len(builder.devices),
            "owns_edges": len(builder.owns_edges),
            "uses_edges": len(builder.uses_edges),
            "pays_edges": len(builder.pays_edges),
        },
    }


def build_legacy_gnn_tensors_from_bundle(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    bundle: Dict[str, Any],
) -> Tuple[List[List[float]], List[List[float]]]:
    """Map real computed bundle stats onto the Step-1 checkpoint's [6] node / [5] edge input layout.

    Replaces old inference constants (``in_deg=out_deg=degree``, ``hour=12``,
    ``velocity=1``, ``time_delta=1``) with true directed counts and kinematics
    while Step 4 transitions the GNN checkpoint to the full multi-level architecture.
    """
    rule_result: RuleAnalysisResult = bundle["rule_result"]
    edge_feats: np.ndarray = bundle["edge_features"]
    valid_edges: List[Dict[str, Any]] = bundle["valid_edges"]

    # Map node list aligned to original `nodes` order
    x_list: List[List[float]] = []
    node_idx_by_id = bundle["node_index_map"]
    node_feats = bundle["node_features"]
    for n in nodes:
        nid = str(getattr(n, "id", ""))
        inflow = float(getattr(n, "inflow_sum", 0.0) or 0.0)
        outflow = float(getattr(n, "outflow_sum", 0.0) or 0.0)
        rstat = rule_result.account_stats.get(nid)
        in_deg = float(getattr(n, "in_degree", None) if getattr(n, "in_degree", None) is not None else (rstat.in_degree if rstat else (getattr(n, "degree", 0) or 0)))
        out_deg = float(getattr(n, "out_degree", None) if getattr(n, "out_degree", None) is not None else (rstat.out_degree if rstat else (getattr(n, "degree", 0) or 0)))
        if nid in node_idx_by_id and len(node_feats) > node_idx_by_id[nid]:
            nf = node_feats[node_idx_by_id[nid]]
            if in_deg == 0.0:
                in_deg = float(nf[2])
            if out_deg == 0.0:
                out_deg = float(nf[3])
        turnover = outflow / (inflow + 1e-4)
        # Never invent is_mule from account_type; set strictly to 0.0 neutral until Step 4 removes slot
        x_list.append([inflow, outflow, in_deg, out_deg, turnover, 0.0])

    # Edge features [amount, log_amount, hour_of_day, velocity, time_delta_hours]
    legacy_edge_attrs: List[List[float]] = []
    for e_idx, edge_dict in enumerate(valid_edges):
        ef = edge_feats[e_idx]
        amt = float(edge_dict["amount"])
        log_amt = float(ef[0])
        hour = float(ef[1])
        velocity = float(ef[6])
        time_delta = float(ef[7])
        legacy_edge_attrs.append([amt, log_amt, hour, velocity, time_delta])

    return x_list, legacy_edge_attrs


def build_pyg_hetero_data(sub: SubgraphExtractionResult, bundle: Dict[str, Any]):
    """Convert a ``SubgraphExtractionResult`` + feature bundle into a PyTorch Geometric ``HeteroData`` object."""
    import torch
    from torch_geometric.data import HeteroData

    data = HeteroData()
    node_feats = bundle["node_features"][:, : len(GNN_NODE_FEATURE_NAMES)]
    data["account"].x = torch.tensor(node_feats, dtype=torch.float32)
    acc_map = bundle["node_index_map"]

    if sub.customer_nodes:
        data["customer"].num_nodes = len(sub.customer_nodes)
    if sub.merchant_nodes:
        data["merchant"].num_nodes = len(sub.merchant_nodes)
    if sub.device_nodes:
        data["device"].num_nodes = len(sub.device_nodes)

    edge_pairs = bundle["edge_pairs"]
    edge_feats = bundle["edge_features"][:, : len(GNN_EDGE_FEATURE_NAMES)]
    if edge_pairs:
        data["account", "TRANSFER", "account"].edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        data["account", "TRANSFER", "account"].edge_attr = torch.tensor(edge_feats, dtype=torch.float32)
    else:
        data["account", "TRANSFER", "account"].edge_index = torch.empty((2, 0), dtype=torch.long)
        data["account", "TRANSFER", "account"].edge_attr = torch.empty((0, len(GNN_EDGE_FEATURE_NAMES)), dtype=torch.float32)

    cust_map = {cid: i for i, cid in enumerate(sub.customer_nodes)}
    mer_map = {mid: i for i, mid in enumerate(sub.merchant_nodes)}
    dev_map = {did: i for i, did in enumerate(sub.device_nodes)}

    owns_pairs = [[cust_map[c], acc_map[a]] for c, a in sub.owns_edges if c in cust_map and a in acc_map]
    if owns_pairs:
        data["customer", "OWNS", "account"].edge_index = torch.tensor(owns_pairs, dtype=torch.long).t().contiguous()
    uses_pairs = [[acc_map[a], dev_map[d]] for a, d in sub.uses_edges if a in acc_map and d in dev_map]
    if uses_pairs:
        data["account", "USES", "device"].edge_index = torch.tensor(uses_pairs, dtype=torch.long).t().contiguous()
    pays_pairs = [[acc_map[p["source"]], mer_map[p["target"]]] for p in sub.pays_edges if p.get("source") in acc_map and p.get("target") in mer_map]
    if pays_pairs:
        data["account", "PAYS", "merchant"].edge_index = torch.tensor(pays_pairs, dtype=torch.long).t().contiguous()

    return data
