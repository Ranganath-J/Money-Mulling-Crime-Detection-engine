"""Reusable, seeded synthetic financial crime & money-muling graph generator.

Generates a heterogeneous financial network with:
- Entities: customers (CUST_*), accounts (ACC_*), merchants (MER_*), devices (DEV_*)
- Relations: TRANSFER (ACC -> ACC), PAYS (ACC -> MER), OWNS (CUST -> ACC), USES (ACC -> DEV)
- Ground-truth mule patterns:
    * cycle (3-5 nodes)
    * fan_in (smurf aggregation)
    * fan_out (dispersal)
    * layered_chain (depth 5-7 hops)
    * rapid_pass_through (near 1:1 in/out within hours)
    * mixed (combined multi-stage mule topologies)
- Realistic normal archetypes & hard negatives:
    * salary (payroll fan-out), rent, merchant_payment (merchant fan-in),
      family_transfer (shared-device P2P + split bills), high_volume_business,
      new_account_normal, round_amount_legit
- Leakage-free entity/ring-partitioned AND temporally ordered train/val/test splits
- Deterministic CSV/JSON output and manifest.json with SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

GENERATOR_VERSION = "2.0.0"
DATASET_VERSION_PREFIX = "v2"

MULE_PATTERNS = (
    "cycle",
    "fan_in",
    "fan_out",
    "layered_chain",
    "rapid_pass_through",
    "mixed",
)

NORMAL_ARCHETYPES = (
    "salary",
    "rent",
    "merchant_payment",
    "family_transfer",
    "high_volume_business",
    "new_account_normal",
    "round_amount_legit",
    "everyday_p2p",
)

CHANNELS = ("online", "mobile", "wire", "atm", "pos")
MERCHANT_CATEGORIES = ("grocery", "utilities", "ecommerce", "telecom", "fuel", "retail")
DEVICE_TYPES = ("mobile_ios", "mobile_android", "web_desktop", "api_client")

TRANSACTION_CSV_COLUMNS = [
    "transaction_id",
    "split",
    "sender_id",
    "receiver_id",
    "sender_customer_id",
    "receiver_customer_id",
    "merchant_id",
    "device_id",
    "amount",
    "currency",
    "timestamp",
    "channel",
    "recent_velocity",
    "historical_avg_amount",
    "historical_std_amount",
    "inflow_outflow_ratio",
    "account_age_days",
    "time_delta_hours",
    "prior_tx_count",
    "label",
    "pattern_type",
    "scenario_id",
    "archetype",
    "chain_hop_depth",
]


@dataclass
class RawTx:
    split: str
    sender_id: str
    receiver_id: str
    merchant_id: Optional[str]
    device_id: str
    amount: float
    timestamp: datetime
    channel: str
    label: int
    pattern_type: str
    scenario_id: Optional[str]
    archetype: str
    chain_hop_depth: int = 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sample_tx_hour(rng: random.Random, is_mule: bool, stealth: bool) -> int:
    if not is_mule or stealth:
        # Daytime / evening heavy distribution (07:00 - 22:00, occasional late night)
        if rng.random() < 0.85:
            return rng.randint(7, 22)
        return rng.choice([0, 1, 2, 3, 4, 5, 6, 23])
    # Non-stealth mules also operate during business hours ~45% of the time for realistic overlap
    if rng.random() < 0.45:
        return rng.randint(8, 21)
    return rng.choice([0, 1, 2, 3, 4, 5, 22, 23])


def _sample_mule_amount(rng: random.Random, np_rng: np.random.Generator, stealth: bool) -> float:
    if stealth:
        # Overlaps heavily with everyday / rent / business amounts
        return round(float(np_rng.uniform(140.0, 2600.0)), 2)
    r = rng.random()
    if r < 0.45:
        return round(float(np_rng.uniform(1800.0, 9850.0)), 2)
    if r < 0.75:
        return round(float(np_rng.uniform(450.0, 2800.0)), 2)
    return round(float(np_rng.uniform(8200.0, 14500.0)), 2)


def _sample_normal_amount(rng: random.Random, np_rng: np.random.Generator, archetype: str) -> float:
    if archetype == "salary":
        return round(float(np_rng.uniform(1400.0, 6800.0)), 2)
    if archetype == "rent":
        return float(rng.choice([850.0, 1100.0, 1250.0, 1500.0, 1800.0, 2200.0, 2600.0, 3200.0]))
    if archetype == "merchant_payment":
        return round(float(np_rng.lognormal(mean=4.1, sigma=0.95) + 8.0), 2)
    if archetype == "high_volume_business":
        return round(float(np_rng.uniform(600.0, 11500.0)), 2)
    if archetype == "round_amount_legit":
        return float(rng.choice([500.0, 1000.0, 1500.0, 2000.0, 3000.0, 5000.0, 7500.0, 9000.0]))
    if archetype == "family_transfer":
        return round(float(np_rng.uniform(120.0, 3500.0)), 2)
    # everyday_p2p / new_account_normal
    if rng.random() < 0.25:
        return round(float(np_rng.uniform(250.0, 2200.0)), 2)
    return round(float(np_rng.exponential(scale=180.0) + 12.0), 2)


def _random_ts_in_window(
    rng: random.Random,
    start: datetime,
    end: datetime,
    is_mule: bool = False,
    stealth: bool = True,
) -> datetime:
    total_days = max(1, (end - start).days)
    day_offset = rng.randint(0, total_days - 1)
    hour = _sample_tx_hour(rng, is_mule=is_mule, stealth=stealth)
    minute = rng.randint(0, 59)
    second = rng.randint(0, 59)
    dt = start + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)
    if dt >= end:
        dt = end - timedelta(minutes=rng.randint(1, 60))
    return dt


def _build_split_entities(
    split_name: str,
    num_accounts: int,
    num_merchants: int,
    split_start: datetime,
    rng: random.Random,
    acc_offset: int,
    cust_offset: int,
    mer_offset: int,
    dev_offset: int,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    """Create disjoint entity pools for a single split (customers, accounts, merchants, devices, OWNS, USES)."""
    # ~0.72 customers per account so some customers own 2 accounts (realistic multi-account households)
    num_customers = max(10, int(round(num_accounts * 0.72)))
    num_devices = max(10, int(round(num_accounts * 0.55)))

    customers: List[Dict[str, Any]] = []
    for i in range(num_customers):
        cust_id = f"CUST_{cust_offset + i + 1:05d}"
        customers.append({
            "customer_id": cust_id,
            "split": split_name,
            "segment": rng.choices(["retail", "affluent", "smb", "student"], weights=[0.55, 0.15, 0.2, 0.1])[0],
        })

    devices: List[Dict[str, Any]] = []
    for i in range(num_devices):
        dev_id = f"DEV_{dev_offset + i + 1:05d}"
        devices.append({
            "device_id": dev_id,
            "split": split_name,
            "device_type": rng.choice(DEVICE_TYPES),
        })

    merchants: List[Dict[str, Any]] = []
    merchant_accounts: List[str] = []
    for i in range(num_merchants):
        mer_id = f"MER_{mer_offset + i + 1:04d}"
        merchants.append({
            "merchant_id": mer_id,
            "split": split_name,
            "category": rng.choice(MERCHANT_CATEGORIES),
        })

    accounts: List[Dict[str, Any]] = []
    owns_edges: List[Dict[str, Any]] = []
    uses_edges: List[Dict[str, Any]] = []

    for i in range(num_accounts):
        acc_id = f"ACC_{acc_offset + i + 1:05d}"
        cust = customers[i] if i < num_customers else rng.choice(customers)
        # Assign role pools: merchant-linked, employer/payroll, high-volume business, new normal, general retail
        role_roll = rng.random()
        if i < num_merchants:
            role = "merchant_settlement"
            merchant_accounts.append(acc_id)
            age_days = rng.randint(180, 1800)
        elif role_roll < 0.03:
            role = "payroll_employer"
            age_days = rng.randint(365, 2000)
        elif role_roll < 0.08:
            role = "high_volume_business"
            age_days = rng.randint(120, 1500)
        elif role_roll < 0.24:
            # New legitimate accounts so account_age_days overlaps heavily with mule accounts
            role = "new_account_normal"
            age_days = rng.randint(1, 55)
        else:
            role = "retail"
            age_days = rng.randint(25, 1460)

        created_at = split_start - timedelta(days=age_days)
        dev = rng.choice(devices)
        accounts.append({
            "account_id": acc_id,
            "customer_id": cust["customer_id"],
            "split": split_name,
            "role": role,
            "merchant_id": merchants[i]["merchant_id"] if i < num_merchants else None,
            "primary_device_id": dev["device_id"],
            "created_at": created_at.isoformat(),
            "is_mule": 0,  # Ground-truth label set only when assigned to a mule scenario
        })
        owns_edges.append({
            "relation": "OWNS",
            "source": cust["customer_id"],
            "target": acc_id,
            "split": split_name,
        })
        uses_edges.append({
            "relation": "USES",
            "source": acc_id,
            "target": dev["device_id"],
            "split": split_name,
        })

    return customers, accounts, merchants, devices, owns_edges, uses_edges


def _plant_mule_scenarios_for_split(
    split_name: str,
    accounts: List[Dict[str, Any]],
    devices: List[Dict[str, Any]],
    uses_edges: List[Dict[str, Any]],
    split_start: datetime,
    split_end: datetime,
    scenarios_per_type: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    scenario_counter_start: int,
) -> Tuple[List[RawTx], Set[str], int, Dict[str, int]]:
    """Plant disjoint ground-truth mule rings/chains in the split's account pool."""
    # Prefer retail and new_account_normal accounts; restrict mule syndicates to ~22% of accounts
    # so account-level mule prevalence stays a realistic minority (~18-22%) while supporting 200+ scenarios/type.
    eligible = [a for a in accounts if a["role"] in ("retail", "new_account_normal")]
    rng.shuffle(eligible)
    mule_pool_size = max(min(len(eligible), 12), int(round(len(eligible) * 0.22)))
    mule_pool = eligible[:mule_pool_size]

    cursor = 0
    txs: List[RawTx] = []
    mule_accounts: Set[str] = set()
    scenario_counts: Dict[str, int] = {p: 0 for p in MULE_PATTERNS}
    scn_idx = scenario_counter_start

    def take_accounts(k: int) -> List[Dict[str, Any]]:
        nonlocal cursor
        if cursor + k <= len(mule_pool):
            picked = mule_pool[cursor : cursor + k]
            cursor += k
            return picked
        return rng.sample(mule_pool, k=min(k, len(mule_pool)))

    acc_by_id = {a["account_id"]: a for a in accounts}

    for pattern in MULE_PATTERNS:
        for _ in range(scenarios_per_type):
            scn_idx += 1
            scn_id = f"SCN_{scn_idx:05d}"
            scenario_counts[pattern] += 1
            stealth = rng.random() < 0.45
            channel = (
                rng.choice(["online", "mobile"])
                if stealth
                else rng.choice(["wire", "online", "mobile", "atm"])
            )
            t0 = _random_ts_in_window(
                rng,
                split_start + timedelta(hours=2),
                split_end - timedelta(hours=36),
                is_mule=True,
                stealth=stealth,
            )

            # Occasionally share a controller device across 2-3 mule accounts in a ring
            ring_device = rng.choice(devices)["device_id"] if rng.random() < 0.35 else None

            def register_mule(acc_dict: Dict[str, Any]) -> str:
                aid = acc_dict["account_id"]
                acc_dict["is_mule"] = 1
                mule_accounts.add(aid)
                if ring_device and rng.random() < 0.6:
                    uses_edges.append({
                        "relation": "USES",
                        "source": aid,
                        "target": ring_device,
                        "split": split_name,
                    })
                return aid

            def dev_for(aid: str) -> str:
                if ring_device and rng.random() < 0.5:
                    return ring_device
                return acc_by_id[aid]["primary_device_id"]

            if pattern == "cycle":
                ring_len = rng.randint(3, 5)
                ring = [register_mule(a) for a in take_accounts(ring_len)]
                amt = _sample_mule_amount(rng, np_rng, stealth=stealth)
                cur_t = t0
                for idx in range(len(ring)):
                    u = ring[idx]
                    v = ring[(idx + 1) % len(ring)]
                    cur_t = cur_t + timedelta(minutes=rng.randint(12, 240))
                    amt = round(max(25.0, amt * float(np_rng.uniform(0.95, 0.995))), 2)
                    txs.append(RawTx(
                        split=split_name,
                        sender_id=u,
                        receiver_id=v,
                        merchant_id=None,
                        device_id=dev_for(u),
                        amount=amt,
                        timestamp=cur_t,
                        channel=channel,
                        label=1,
                        pattern_type="cycle",
                        scenario_id=scn_id,
                        archetype="mule_cycle",
                        chain_hop_depth=len(ring),
                    ))

            elif pattern == "fan_in":
                fan_count = rng.randint(4, 9)
                nodes = [register_mule(a) for a in take_accounts(fan_count + 1)]
                aggregator = nodes[0]
                senders = nodes[1:]
                cur_t = t0
                total_in = 0.0
                for s in senders:
                    cur_t = cur_t + timedelta(minutes=rng.randint(5, 160))
                    amt = _sample_mule_amount(rng, np_rng, stealth=stealth)
                    total_in += amt
                    txs.append(RawTx(
                        split=split_name,
                        sender_id=s,
                        receiver_id=aggregator,
                        merchant_id=None,
                        device_id=dev_for(s),
                        amount=amt,
                        timestamp=cur_t,
                        channel=channel,
                        label=1,
                        pattern_type="fan_in",
                        scenario_id=scn_id,
                        archetype="mule_fan_in",
                    ))
                # Optional consolidation exit transfer
                if rng.random() < 0.7:
                    exit_acc = register_mule(take_accounts(1)[0])
                    txs.append(RawTx(
                        split=split_name,
                        sender_id=aggregator,
                        receiver_id=exit_acc,
                        merchant_id=None,
                        device_id=dev_for(aggregator),
                        amount=round(total_in * float(np_rng.uniform(0.88, 0.98)), 2),
                        timestamp=cur_t + timedelta(minutes=rng.randint(15, 180)),
                        channel="wire" if not stealth else channel,
                        label=1,
                        pattern_type="fan_in",
                        scenario_id=scn_id,
                        archetype="mule_fan_in",
                    ))

            elif pattern == "fan_out":
                fan_count = rng.randint(4, 9)
                nodes = [register_mule(a) for a in take_accounts(fan_count + 1)]
                disperser = nodes[0]
                receivers = nodes[1:]
                cur_t = t0
                for r in receivers:
                    cur_t = cur_t + timedelta(minutes=rng.randint(5, 150))
                    amt = _sample_mule_amount(rng, np_rng, stealth=stealth)
                    txs.append(RawTx(
                        split=split_name,
                        sender_id=disperser,
                        receiver_id=r,
                        merchant_id=None,
                        device_id=dev_for(disperser),
                        amount=amt,
                        timestamp=cur_t,
                        channel=channel,
                        label=1,
                        pattern_type="fan_out",
                        scenario_id=scn_id,
                        archetype="mule_fan_out",
                    ))

            elif pattern == "layered_chain":
                # Depth 5 to 7 hops -> 6 to 8 accounts
                hops = rng.randint(5, 7)
                chain = [register_mule(a) for a in take_accounts(hops + 1)]
                amt = _sample_mule_amount(rng, np_rng, stealth=stealth)
                cur_t = t0
                for hop_idx in range(hops):
                    u, v = chain[hop_idx], chain[hop_idx + 1]
                    cur_t = cur_t + timedelta(minutes=rng.randint(10, 180))
                    amt = round(max(25.0, amt * float(np_rng.uniform(0.94, 0.99))), 2)
                    txs.append(RawTx(
                        split=split_name,
                        sender_id=u,
                        receiver_id=v,
                        merchant_id=None,
                        device_id=dev_for(u),
                        amount=amt,
                        timestamp=cur_t,
                        channel=channel,
                        label=1,
                        pattern_type="layered_chain",
                        scenario_id=scn_id,
                        archetype="mule_layered_chain",
                        chain_hop_depth=hops,
                    ))

            elif pattern == "rapid_pass_through":
                hops = rng.randint(2, 3)
                chain = [register_mule(a) for a in take_accounts(hops + 1)]
                amt = _sample_mule_amount(rng, np_rng, stealth=stealth)
                cur_t = t0
                for hop_idx in range(hops):
                    u, v = chain[hop_idx], chain[hop_idx + 1]
                    cur_t = cur_t + timedelta(minutes=rng.randint(4, 120))
                    amt = round(max(25.0, amt * float(np_rng.uniform(0.93, 1.02))), 2)
                    txs.append(RawTx(
                        split=split_name,
                        sender_id=u,
                        receiver_id=v,
                        merchant_id=None,
                        device_id=dev_for(u),
                        amount=amt,
                        timestamp=cur_t,
                        channel=channel,
                        label=1,
                        pattern_type="rapid_pass_through",
                        scenario_id=scn_id,
                        archetype="mule_rapid_pass_through",
                        chain_hop_depth=hops,
                    ))

            elif pattern == "mixed":
                # Fan-in (3-4 senders -> hub) -> layered chain (3-4 hops) -> cycle or fan-out + repeated transfer
                fan_senders = [register_mule(a) for a in take_accounts(rng.randint(3, 4))]
                hub = register_mule(take_accounts(1)[0])
                chain_rest = [register_mule(a) for a in take_accounts(rng.randint(3, 4))]
                cur_t = t0
                total_amt = 0.0
                for s in fan_senders:
                    cur_t = cur_t + timedelta(minutes=rng.randint(5, 90))
                    amt = _sample_mule_amount(rng, np_rng, stealth=stealth)
                    total_amt += amt
                    txs.append(RawTx(
                        split=split_name,
                        sender_id=s,
                        receiver_id=hub,
                        merchant_id=None,
                        device_id=dev_for(s),
                        amount=amt,
                        timestamp=cur_t,
                        channel=channel,
                        label=1,
                        pattern_type="mixed",
                        scenario_id=scn_id,
                        archetype="mule_mixed",
                    ))
                    # Occasional repeated transfer from same smurf
                    if rng.random() < 0.4:
                        cur_t = cur_t + timedelta(minutes=rng.randint(8, 60))
                        rep_amt = round(amt * float(np_rng.uniform(0.6, 0.95)), 2)
                        total_amt += rep_amt
                        txs.append(RawTx(
                            split=split_name,
                            sender_id=s,
                            receiver_id=hub,
                            merchant_id=None,
                            device_id=dev_for(s),
                            amount=rep_amt,
                            timestamp=cur_t,
                            channel=channel,
                            label=1,
                            pattern_type="mixed",
                            scenario_id=scn_id,
                            archetype="mule_mixed",
                        ))

                chain_nodes = [hub] + chain_rest
                hop_amt = round(total_amt * 0.95, 2)
                for idx in range(len(chain_nodes) - 1):
                    u, v = chain_nodes[idx], chain_nodes[idx + 1]
                    cur_t = cur_t + timedelta(minutes=rng.randint(10, 120))
                    hop_amt = round(max(50.0, hop_amt * float(np_rng.uniform(0.92, 0.98))), 2)
                    txs.append(RawTx(
                        split=split_name,
                        sender_id=u,
                        receiver_id=v,
                        merchant_id=None,
                        device_id=dev_for(u),
                        amount=hop_amt,
                        timestamp=cur_t,
                        channel=channel,
                        label=1,
                        pattern_type="mixed",
                        scenario_id=scn_id,
                        archetype="mule_mixed",
                        chain_hop_depth=len(chain_nodes) - 1,
                    ))
                # Close back-edge cycle to hub or first fan sender
                cur_t = cur_t + timedelta(minutes=rng.randint(15, 180))
                txs.append(RawTx(
                    split=split_name,
                    sender_id=chain_nodes[-1],
                    receiver_id=fan_senders[0],
                    merchant_id=None,
                    device_id=dev_for(chain_nodes[-1]),
                    amount=round(hop_amt * float(np_rng.uniform(0.90, 0.97)), 2),
                    timestamp=cur_t,
                    channel=channel,
                    label=1,
                    pattern_type="mixed",
                    scenario_id=scn_id,
                    archetype="mule_mixed",
                    chain_hop_depth=len(chain_nodes),
                ))

    return txs, mule_accounts, scn_idx, scenario_counts


def _generate_normal_transactions_for_split(
    split_name: str,
    accounts: List[Dict[str, Any]],
    merchants: List[Dict[str, Any]],
    split_start: datetime,
    split_end: datetime,
    target_normal_count: int,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Tuple[List[RawTx], List[Dict[str, Any]], Dict[str, int]]:
    """Generate realistic normal activity & hard negatives within a split."""
    txs: List[RawTx] = []
    pays_edges: List[Dict[str, Any]] = []
    archetype_counts: Dict[str, int] = {a: 0 for a in NORMAL_ARCHETYPES}

    retail_accs = [a for a in accounts if a["role"] in ("retail", "new_account_normal")]
    new_accs = [a for a in accounts if a["role"] == "new_account_normal"] or retail_accs
    employers = [a for a in accounts if a["role"] == "payroll_employer"] or retail_accs[:5]
    biz_accs = [a for a in accounts if a["role"] == "high_volume_business"] or retail_accs[:10]
    merchant_accs = [a for a in accounts if a["role"] == "merchant_settlement"]

    # 1. Payroll / Salaries (hard negative fan-out: employers pay fixed employee subsets periodically)
    payroll_target = int(target_normal_count * 0.08)
    for emp in employers:
        staff = rng.sample(retail_accs, k=min(len(retail_accs), rng.randint(8, 25)))
        base_pay_day = split_start + timedelta(days=rng.randint(0, 6))
        while len([1 for t in txs if t.archetype == "salary"]) < payroll_target:
            for worker in staff:
                if worker["account_id"] == emp["account_id"]:
                    continue
                pay_ts = base_pay_day + timedelta(hours=rng.randint(8, 11), minutes=rng.randint(0, 59))
                if pay_ts >= split_end:
                    break
                amt = _sample_normal_amount(rng, np_rng, "salary")
                txs.append(RawTx(
                    split=split_name,
                    sender_id=emp["account_id"],
                    receiver_id=worker["account_id"],
                    merchant_id=None,
                    device_id=emp["primary_device_id"],
                    amount=amt,
                    timestamp=pay_ts,
                    channel="wire",
                    label=0,
                    pattern_type="normal",
                    scenario_id=None,
                    archetype="salary",
                ))
                archetype_counts["salary"] += 1
            base_pay_day = base_pay_day + timedelta(days=14)
            if base_pay_day >= split_end:
                break
        if archetype_counts["salary"] >= payroll_target:
            break

    # 2. High-volume legitimate businesses (hard negative for velocity & rapid flow)
    hv_target = int(target_normal_count * 0.12)
    while archetype_counts["high_volume_business"] < hv_target and biz_accs:
        biz = rng.choice(biz_accs)
        burst_start = _random_ts_in_window(rng, split_start, split_end - timedelta(hours=4))
        burst_n = rng.randint(4, 12)
        for step in range(burst_n):
            dst = rng.choice(merchant_accs or retail_accs)
            if dst["account_id"] == biz["account_id"]:
                continue
            ts = burst_start + timedelta(minutes=step * rng.randint(3, 25))
            if ts >= split_end:
                break
            amt = _sample_normal_amount(rng, np_rng, "high_volume_business")
            mer_id = dst["merchant_id"]
            txs.append(RawTx(
                split=split_name,
                sender_id=biz["account_id"],
                receiver_id=dst["account_id"],
                merchant_id=mer_id,
                device_id=biz["primary_device_id"],
                amount=amt,
                timestamp=ts,
                channel=rng.choice(["wire", "online"]),
                label=0,
                pattern_type="normal",
                scenario_id=None,
                archetype="high_volume_business",
            ))
            archetype_counts["high_volume_business"] += 1
            if mer_id:
                pays_edges.append({
                    "relation": "PAYS",
                    "source": biz["account_id"],
                    "target": mer_id,
                    "amount": amt,
                    "timestamp": ts.isoformat(),
                    "split": split_name,
                })

    # 3. Family transfers & shared-bill quick split (hard negative for pass-through & shared device)
    fam_target = int(target_normal_count * 0.10)
    while archetype_counts["family_transfer"] < fam_target and len(retail_accs) >= 3:
        pair = rng.sample(retail_accs, 3)
        t_fam = _random_ts_in_window(rng, split_start, split_end - timedelta(hours=6))
        amt = _sample_normal_amount(rng, np_rng, "family_transfer")
        shared_dev = pair[0]["primary_device_id"]
        txs.append(RawTx(
            split=split_name,
            sender_id=pair[0]["account_id"],
            receiver_id=pair[1]["account_id"],
            merchant_id=None,
            device_id=shared_dev,
            amount=amt,
            timestamp=t_fam,
            channel=rng.choice(["mobile", "online"]),
            label=0,
            pattern_type="normal",
            scenario_id=None,
            archetype="family_transfer",
        ))
        archetype_counts["family_transfer"] += 1
        # 30% chance roommate/spouse forwards a comparable bill share quickly
        if rng.random() < 0.30:
            t_fwd = t_fam + timedelta(minutes=rng.randint(15, 180))
            dst_acc = pair[2] if not merchant_accs or rng.random() < 0.5 else rng.choice(merchant_accs)
            txs.append(RawTx(
                split=split_name,
                sender_id=pair[1]["account_id"],
                receiver_id=dst_acc["account_id"],
                merchant_id=dst_acc["merchant_id"],
                device_id=shared_dev,
                amount=round(amt * float(np_rng.uniform(0.85, 1.05)), 2),
                timestamp=t_fwd,
                channel="online",
                label=0,
                pattern_type="normal",
                scenario_id=None,
                archetype="family_transfer",
            ))
            archetype_counts["family_transfer"] += 1

    # 4. Fill remaining normal volume across merchant_payment (hard negative fan-in),
    #    rent, round_amount_legit, new_account_normal, and everyday_p2p
    remaining_choices = (
        ["merchant_payment"] * 38
        + ["everyday_p2p"] * 28
        + ["new_account_normal"] * 14
        + ["rent"] * 12
        + ["round_amount_legit"] * 8
    )

    while len(txs) < target_normal_count:
        archetype = rng.choice(remaining_choices)
        if archetype == "new_account_normal":
            src = rng.choice(new_accs)
            dst = rng.choice(merchant_accs or retail_accs)
        elif archetype == "merchant_payment" and merchant_accs:
            src = rng.choice(retail_accs)
            dst = rng.choice(merchant_accs)
        else:
            src = rng.choice(retail_accs)
            dst = rng.choice(retail_accs)

        if src["account_id"] == dst["account_id"]:
            continue

        ts = _random_ts_in_window(rng, split_start, split_end, is_mule=False, stealth=True)
        amt = _sample_normal_amount(rng, np_rng, archetype)
        if archetype == "merchant_payment":
            channel = rng.choice(["pos", "online", "mobile"])
        elif archetype in ("rent", "round_amount_legit"):
            channel = rng.choice(["online", "wire", "mobile"])
        else:
            channel = rng.choice(["online", "mobile", "pos", "atm"])

        mer_id = dst["merchant_id"]
        txs.append(RawTx(
            split=split_name,
            sender_id=src["account_id"],
            receiver_id=dst["account_id"],
            merchant_id=mer_id,
            device_id=src["primary_device_id"],
            amount=amt,
            timestamp=ts,
            channel=channel,
            label=0,
            pattern_type="normal",
            scenario_id=None,
            archetype=archetype,
        ))
        archetype_counts[archetype] += 1
        if mer_id:
            pays_edges.append({
                "relation": "PAYS",
                "source": src["account_id"],
                "target": mer_id,
                "amount": amt,
                "timestamp": ts.isoformat(),
                "split": split_name,
            })

    return txs, pays_edges, archetype_counts


def _enrich_chronological_features(
    txs: List[RawTx],
    accounts: List[Dict[str, Any]],
    tx_id_start: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Sort split transactions chronologically and compute leakage-free prior-only features."""
    txs_sorted = sorted(txs, key=lambda t: (t.timestamp, t.sender_id, t.receiver_id, t.amount))
    acc_meta = {a["account_id"]: a for a in accounts}

    # Per-account prior history (outbound & inbound strictly prior to current tx)
    outbound_history: Dict[str, List[Tuple[datetime, float]]] = defaultdict(list)
    inbound_sum: Dict[str, float] = defaultdict(float)
    outbound_sum: Dict[str, float] = defaultdict(float)
    last_tx_time: Dict[str, datetime] = {}

    enriched_rows: List[Dict[str, Any]] = []
    transfer_edges: List[Dict[str, Any]] = []

    tx_counter = tx_id_start
    for tx in txs_sorted:
        tx_counter += 1
        tx_id = f"TXN_{tx_counter:06d}"

        sender_info = acc_meta[tx.sender_id]
        receiver_info = acc_meta[tx.receiver_id]
        sender_created = datetime.fromisoformat(sender_info["created_at"])
        account_age_days = max(0, int((tx.timestamp - sender_created).total_seconds() // 86400))

        # Compute prior-only rolling statistics for sender
        prior_out = outbound_history[tx.sender_id]
        prior_tx_count = len(prior_out)
        if prior_tx_count > 0:
            amounts = [a for _, a in prior_out]
            hist_avg = float(sum(amounts) / len(amounts))
            variance = sum((a - hist_avg) ** 2 for a in amounts) / len(amounts)
            hist_std = float(math.sqrt(variance))
            cutoff_1h = tx.timestamp - timedelta(hours=1)
            recent_vel = sum(1 for ts, _ in prior_out if ts >= cutoff_1h)
        else:
            hist_avg = 0.0
            hist_std = 0.0
            recent_vel = 0

        prev_ts = last_tx_time.get(tx.sender_id)
        if prev_ts is not None:
            time_delta_hours = max(0.01, (tx.timestamp - prev_ts).total_seconds() / 3600.0)
        else:
            time_delta_hours = 24.0

        in_tot = inbound_sum[tx.sender_id]
        out_tot = outbound_sum[tx.sender_id]
        inflow_outflow = (in_tot / out_tot) if out_tot > 0 else (1.0 if in_tot == 0 else min(10.0, in_tot / max(1.0, tx.amount)))

        ts_iso = tx.timestamp.isoformat()
        row = {
            "transaction_id": tx_id,
            "split": tx.split,
            "sender_id": tx.sender_id,
            "receiver_id": tx.receiver_id,
            "sender_customer_id": sender_info["customer_id"],
            "receiver_customer_id": receiver_info["customer_id"],
            "merchant_id": tx.merchant_id or "",
            "device_id": tx.device_id,
            "amount": round(tx.amount, 2),
            "currency": "USD",
            "timestamp": ts_iso,
            "channel": tx.channel,
            "recent_velocity": int(recent_vel),
            "historical_avg_amount": round(hist_avg, 2),
            "historical_std_amount": round(hist_std, 2),
            "inflow_outflow_ratio": round(float(inflow_outflow), 4),
            "account_age_days": int(account_age_days),
            "time_delta_hours": round(float(time_delta_hours), 3),
            "prior_tx_count": int(prior_tx_count),
            "label": int(tx.label),
            "pattern_type": tx.pattern_type,
            "scenario_id": tx.scenario_id or "",
            "archetype": tx.archetype,
            "chain_hop_depth": int(tx.chain_hop_depth),
        }
        enriched_rows.append(row)

        transfer_edges.append({
            "relation": "TRANSFER",
            "transaction_id": tx_id,
            "source": tx.sender_id,
            "target": tx.receiver_id,
            "amount": row["amount"],
            "timestamp": ts_iso,
            "channel": tx.channel,
            "split": tx.split,
            "label": row["label"],
            "pattern_type": tx.pattern_type,
            "scenario_id": tx.scenario_id or "",
        })

        # Update rolling state strictly AFTER extracting features for this transaction
        outbound_history[tx.sender_id].append((tx.timestamp, tx.amount))
        outbound_sum[tx.sender_id] += tx.amount
        inbound_sum[tx.receiver_id] += tx.amount
        last_tx_time[tx.sender_id] = tx.timestamp

    return enriched_rows, transfer_edges, tx_counter


def generate_dataset(
    output_dir: Path,
    seed: int = 42,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """Generate versioned synthetic dataset with train/val/test splits and manifest.json."""
    if scale <= 0:
        raise ValueError("scale must be positive")

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Full scale (1.0): ~50,000 transactions across ~5,000 accounts, 250 scenarios per mule type (1,500 total)
    total_accounts = max(120, int(round(5000 * scale)))
    total_txs_target = max(1200, int(round(50000 * scale)))
    total_scenarios_per_type = max(6, int(round(250 * scale)))

    split_specs = [
        ("train", 0.70, datetime(2026, 7, 1, 0, 0, 0, tzinfo=timezone.utc), datetime(2026, 8, 12, 0, 0, 0, tzinfo=timezone.utc)),
        ("val", 0.15, datetime(2026, 8, 12, 0, 0, 0, tzinfo=timezone.utc), datetime(2026, 8, 21, 0, 0, 0, tzinfo=timezone.utc)),
        ("test", 0.15, datetime(2026, 8, 21, 0, 0, 0, tzinfo=timezone.utc), datetime(2026, 8, 30, 0, 0, 0, tzinfo=timezone.utc)),
    ]

    all_customers: List[Dict[str, Any]] = []
    all_accounts: List[Dict[str, Any]] = []
    all_merchants: List[Dict[str, Any]] = []
    all_devices: List[Dict[str, Any]] = []
    all_relations: List[Dict[str, Any]] = []

    acc_offset = 0
    cust_offset = 0
    mer_offset = 0
    dev_offset = 0
    scn_offset = 0
    tx_offset = 0

    split_manifests: Dict[str, Any] = {}
    file_hashes: Dict[str, str] = {}

    for split_name, ratio, t_start, t_end in split_specs:
        split_accounts_n = max(40, int(round(total_accounts * ratio)))
        split_merchants_n = max(5, int(round(split_accounts_n * 0.08)))
        split_scenarios_per_type = max(1, int(round(total_scenarios_per_type * ratio)))
        split_total_tx_target = max(350, int(round(total_txs_target * ratio)))

        customers, accounts, merchants, devices, owns_edges, uses_edges = _build_split_entities(
            split_name=split_name,
            num_accounts=split_accounts_n,
            num_merchants=split_merchants_n,
            split_start=t_start,
            rng=rng,
            acc_offset=acc_offset,
            cust_offset=cust_offset,
            mer_offset=mer_offset,
            dev_offset=dev_offset,
        )
        acc_offset += len(accounts)
        cust_offset += len(customers)
        mer_offset += len(merchants)
        dev_offset += len(devices)

        mule_txs, mule_accounts, scn_offset, scn_counts = _plant_mule_scenarios_for_split(
            split_name=split_name,
            accounts=accounts,
            devices=devices,
            uses_edges=uses_edges,
            split_start=t_start,
            split_end=t_end,
            scenarios_per_type=split_scenarios_per_type,
            rng=rng,
            np_rng=np_rng,
            scenario_counter_start=scn_offset,
        )

        target_normal_n = max(200, split_total_tx_target - len(mule_txs))
        normal_txs, pays_edges, archetype_counts = _generate_normal_transactions_for_split(
            split_name=split_name,
            accounts=accounts,
            merchants=merchants,
            split_start=t_start,
            split_end=t_end,
            target_normal_count=target_normal_n,
            rng=rng,
            np_rng=np_rng,
        )

        combined_txs = mule_txs + normal_txs
        enriched_rows, transfer_edges, tx_offset = _enrich_chronological_features(
            combined_txs,
            accounts=accounts,
            tx_id_start=tx_offset,
        )

        csv_path = output_dir / f"{split_name}_transactions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=TRANSACTION_CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(enriched_rows)
        file_hashes[csv_path.name] = _sha256_file(csv_path)

        suspicious_count = sum(1 for r in enriched_rows if r["label"] == 1)
        normal_count = len(enriched_rows) - suspicious_count
        tx_pattern_counts: Dict[str, int] = {p: 0 for p in ("normal",) + MULE_PATTERNS}
        for r in enriched_rows:
            tx_pattern_counts[r["pattern_type"]] = tx_pattern_counts.get(r["pattern_type"], 0) + 1

        chain_depths = [r["chain_hop_depth"] for r in enriched_rows if r["pattern_type"] == "layered_chain"]

        split_manifests[split_name] = {
            "file": csv_path.name,
            "time_window_utc": {"start": t_start.isoformat(), "end": t_end.isoformat()},
            "transaction_count": len(enriched_rows),
            "suspicious_count": suspicious_count,
            "normal_count": normal_count,
            "suspicious_rate": round(suspicious_count / max(1, len(enriched_rows)), 4),
            "account_count": len(accounts),
            "mule_account_count": len(mule_accounts),
            "customer_count": len(customers),
            "merchant_count": len(merchants),
            "device_count": len(devices),
            "scenario_counts": scn_counts,
            "transaction_pattern_counts": tx_pattern_counts,
            "layered_chain_hop_range": {
                "min": min(chain_depths) if chain_depths else None,
                "max": max(chain_depths) if chain_depths else None,
            },
            "normal_archetype_counts": archetype_counts,
        }

        all_customers.extend(customers)
        all_accounts.extend(accounts)
        all_merchants.extend(merchants)
        all_devices.extend(devices)
        all_relations.extend(owns_edges)
        all_relations.extend(uses_edges)
        all_relations.extend(pays_edges)
        all_relations.extend(transfer_edges)

    entities_path = output_dir / "entities.json"
    with entities_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "customers": all_customers,
                "accounts": all_accounts,
                "merchants": all_merchants,
                "devices": all_devices,
            },
            f,
            indent=2,
        )
    file_hashes[entities_path.name] = _sha256_file(entities_path)

    relations_path = output_dir / "relations.json"
    with relations_path.open("w", encoding="utf-8") as f:
        json.dump(all_relations, f, indent=2)
    file_hashes[relations_path.name] = _sha256_file(relations_path)

    relation_counts: Dict[str, int] = defaultdict(int)
    for rel in all_relations:
        relation_counts[rel["relation"]] += 1

    total_tx = sum(s["transaction_count"] for s in split_manifests.values())
    total_susp = sum(s["suspicious_count"] for s in split_manifests.values())

    manifest = {
        "dataset_version": f"{DATASET_VERSION_PREFIX}-seed{seed}-scale{scale}",
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "scale": scale,
        "split_logic": "disjoint_entity_ring_partitions_and_non_overlapping_temporal_windows",
        "totals": {
            "transactions": total_tx,
            "suspicious_transactions": total_susp,
            "normal_transactions": total_tx - total_susp,
            "suspicious_rate": round(total_susp / max(1, total_tx), 4),
            "customers": len(all_customers),
            "accounts": len(all_accounts),
            "mule_accounts": sum(1 for a in all_accounts if a["is_mule"] == 1),
            "merchants": len(all_merchants),
            "devices": len(all_devices),
        },
        "relation_counts": dict(relation_counts),
        "splits": split_manifests,
        "file_hashes": file_hashes,
    }

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate seeded synthetic heterogeneous financial crime datasets."
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Dataset scale factor (1.0 ~= 50,000 transactions, 5,000 accounts)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data" / "v2",
        help="Target output directory for splits, entities, relations, and manifest.json",
    )
    args = parser.parse_args(argv)
    manifest = generate_dataset(output_dir=args.output_dir, seed=args.seed, scale=args.scale)
    print(json.dumps({
        "dataset_version": manifest["dataset_version"],
        "output_dir": str(args.output_dir),
        "totals": manifest["totals"],
        "relation_counts": manifest["relation_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
