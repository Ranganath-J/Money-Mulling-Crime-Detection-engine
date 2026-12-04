import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from app.data.generator import MULE_PATTERNS, NORMAL_ARCHETYPES, generate_dataset
from app.features.feature_extractor import TransactionFeatureExtractor


def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def test_generator_reproducibility_sha256(tmp_path: Path):
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    manifest_a = generate_dataset(output_dir=dir_a, seed=123, scale=0.05)
    manifest_b = generate_dataset(output_dir=dir_b, seed=123, scale=0.05)

    assert manifest_a["dataset_version"] == manifest_b["dataset_version"]
    assert manifest_a["file_hashes"] == manifest_b["file_hashes"]
    assert manifest_a["totals"] == manifest_b["totals"]


def test_split_overlap_and_temporal_isolation(tmp_path: Path):
    out_dir = tmp_path / "ds_split"
    manifest = generate_dataset(output_dir=out_dir, seed=42, scale=0.1)

    train_df = _load_csv(out_dir / "train_transactions.csv")
    val_df = _load_csv(out_dir / "val_transactions.csv")
    test_df = _load_csv(out_dir / "test_transactions.csv")

    # 1. No scenario/ring appears in more than one split
    train_scns = set(train_df["scenario_id"]) - {""}
    val_scns = set(val_df["scenario_id"]) - {""}
    test_scns = set(test_df["scenario_id"]) - {""}
    assert train_scns.isdisjoint(val_scns)
    assert train_scns.isdisjoint(test_scns)
    assert val_scns.isdisjoint(test_scns)

    # 2. No entity (account, customer, merchant, device) overlaps across splits
    for col_pair in [("sender_id", "receiver_id"), ("sender_customer_id", "receiver_customer_id")]:
        train_ents = set(train_df[col_pair[0]]) | set(train_df[col_pair[1]])
        val_ents = set(val_df[col_pair[0]]) | set(val_df[col_pair[1]])
        test_ents = set(test_df[col_pair[0]]) | set(test_df[col_pair[1]])
        assert train_ents.isdisjoint(val_ents)
        assert train_ents.isdisjoint(test_ents)
        assert val_ents.isdisjoint(test_ents)

    train_devs = set(train_df["device_id"])
    val_devs = set(val_df["device_id"])
    test_devs = set(test_df["device_id"])
    assert train_devs.isdisjoint(val_devs)
    assert train_devs.isdisjoint(test_devs)
    assert val_devs.isdisjoint(test_devs)

    # 3. Strict non-overlapping temporal boundaries across splits
    train_max_ts = pd.to_datetime(train_df["timestamp"]).max()
    val_min_ts = pd.to_datetime(val_df["timestamp"]).min()
    val_max_ts = pd.to_datetime(val_df["timestamp"]).max()
    test_min_ts = pd.to_datetime(test_df["timestamp"]).min()
    assert train_max_ts < val_min_ts
    assert val_max_ts < test_min_ts

    # 4. Every split has all 6 mule patterns, 5+ hop chains, and normal hard negatives
    for split_name in ("train", "val", "test"):
        split_info = manifest["splits"][split_name]
        for pat in MULE_PATTERNS:
            assert split_info["scenario_counts"][pat] >= 1
            assert split_info["transaction_pattern_counts"][pat] >= 1
        assert split_info["layered_chain_hop_range"]["min"] >= 5
        assert split_info["layered_chain_hop_range"]["max"] >= 5
        for arch in ("salary", "rent", "merchant_payment", "family_transfer", "high_volume_business", "new_account_normal", "round_amount_legit"):
            assert split_info["normal_archetype_counts"][arch] >= 1


def test_no_label_leakage_and_safe_ids_and_hetero_relations(tmp_path: Path):
    out_dir = tmp_path / "ds_leak"
    generate_dataset(output_dir=out_dir, seed=42, scale=0.1)

    with (out_dir / "entities.json").open(encoding="utf-8") as f:
        entities = json.load(f)
    with (out_dir / "relations.json").open(encoding="utf-8") as f:
        relations = json.load(f)

    assert all(c["customer_id"].startswith("CUST_") for c in entities["customers"])
    assert all(a["account_id"].startswith("ACC_") for a in entities["accounts"])
    assert all(m["merchant_id"].startswith("MER_") for m in entities["merchants"])
    assert all(d["device_id"].startswith("DEV_") for d in entities["devices"])

    rel_types = {r["relation"] for r in relations}
    assert rel_types == {"TRANSFER", "PAYS", "OWNS", "USES"}

    # Chronological prior-only check: first tx per sender must have prior_tx_count == 0 & historical_avg_amount == 0
    for split_file in ("train_transactions.csv", "val_transactions.csv", "test_transactions.csv"):
        df = _load_csv(out_dir / split_file)
        assert df["transaction_id"].str.startswith("TXN_").all()
        assert pd.to_datetime(df["timestamp"]).is_monotonic_increasing

        seen_senders = set()
        for row in df.itertuples(index=False):
            if row.sender_id not in seen_senders:
                assert row.prior_tx_count == 0
                assert float(row.historical_avg_amount) == 0.0
                assert int(row.recent_velocity) == 0
                seen_senders.add(row.sender_id)


def test_single_feature_separability_below_threshold(tmp_path: Path):
    # Check both a fresh generated dataset and the full v2 dataset if present
    out_dir = tmp_path / "ds_sep"
    generate_dataset(output_dir=out_dir, seed=42, scale=0.15)
    candidate_paths = [out_dir / "test_transactions.csv"]
    full_v2_test = Path(__file__).resolve().parent.parent / "data" / "v2" / "test_transactions.csv"
    if full_v2_test.exists():
        candidate_paths.append(full_v2_test)

    for csv_path in candidate_paths:
        df = _load_csv(csv_path)
        rows = df.to_dict("records")
        for r in rows:
            r["context"] = {
                "recent_velocity": r["recent_velocity"],
                "historical_avg_amount": r["historical_avg_amount"],
                "historical_std_amount": r["historical_std_amount"],
                "inflow_outflow_ratio": r["inflow_outflow_ratio"],
                "account_age_days": r["account_age_days"],
            }
        X = TransactionFeatureExtractor.extract_dataframe(rows)
        X["time_delta_hours"] = df["time_delta_hours"].astype(float)
        X["prior_tx_count"] = df["prior_tx_count"].astype(float)
        y = df["label"].astype(int).values

        for col in X.columns:
            auc = roc_auc_score(y, X[col].values)
            sym_auc = max(auc, 1.0 - auc)
            assert sym_auc <= 0.85, f"Feature {col} in {csv_path} is too separable on its own: ROC-AUC={sym_auc:.4f}"
