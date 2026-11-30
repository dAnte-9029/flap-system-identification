"""Project only authorized flight identities, then call the original native-data producers."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from scope import HISTORICAL, Scope, V5, sha
from construct import date_status, source
from frozen import ROOT, V1, dump


def verify_original_parquet(scope: Scope, receipt: Path):
    if scope.name != HISTORICAL or scope.permission.get("approved") is not True:
        raise PermissionError("original test container hashing requires route A authorization")
    manifest = json.loads((scope.dataset / "dataset_manifest.json").read_text())
    records = []
    for name, expected in sorted(manifest["artifact_sha256"].items()):
        if name.endswith(".parquet"):
            path = scope.dataset / name
            observed = sha(path)
            records.append(dict(file=name, bytes=path.stat().st_size, registered_sha256=expected,
                                observed_sha256=observed, matched=observed == expected))
    checks = pd.DataFrame(records)
    checks.to_csv(receipt, index=False)
    if checks.empty or not checks.matched.all():
        raise ValueError(f"original Parquet integrity check failed; see {receipt}")


def project_tables(scope: Scope, destination: Path, topics):
    if scope.partition == "test" and (scope.name != HISTORICAL or scope.permission.get("approved") is not True):
        raise PermissionError("metadata-only cohort cannot read held-out observations")
    part = scope.partition
    ids = {r["flight_id"] for r in scope.members}
    manifest = json.loads((scope.dataset / "dataset_manifest.json").read_text())
    # Preserve partition labels. The historical cohort never masquerades as validation.
    dump(destination / "flight_provenance.json", scope.members)
    dump(destination / "dataset_manifest.json", {"dataset_id": manifest["dataset_id"]})
    sources = []
    for stem in ["windows", "samples", *["native_" + name for name in topics]]:
        name = f"{stem}_{part}.parquet"
        table = pq.read_table(scope.dataset / name, filters=[("flight_id", "in", sorted(ids))])
        observed = set(table.column("flight_id").unique().to_pylist())
        if not observed.issubset(ids):
            raise ValueError(f"foreign flight in {name}")
        pq.write_table(table, destination / name)
        sources.append(dict(file=name, registered_parent_sha256=manifest["artifact_sha256"][name],
                            projection_sha256=sha(destination / name), rows=len(table), flights=len(observed)))
    return pd.DataFrame(sources)


def prepare(scope: Scope, cache: Path, result: Path):
    if scope.name == HISTORICAL:
        verify_original_parquet(scope, result / "original_parquet_sha256.csv")
    scoped, hist, tapes = [cache / name for name in ("source", "history", "control")]
    for directory in (scoped, hist, tapes):
        directory.mkdir()
    part = scope.partition
    rows = {r["flight_id"]: r for r in scope.members}
    old = source("history_data", V5.parent / "history_slow_fast_v1/prepare.py")
    control = source("control_data", V5.parent / "controlled_slow_fast_v1/controls.py")
    cycle = source("native_data", V1 / "prepare.py")
    project_tables(scope, scoped, old.TOPICS).to_csv(result / "source_identity.csv", index=False)
    config = yaml.safe_load((ROOT / "configs/data/velocity_rate_dataset_registry.yaml").read_text())
    old.prepare(scoped, part, hist, config, allow_test=(scope.name == HISTORICAL))
    control.prepare(scoped, hist, tapes, part)
    native = cache / "native"
    cycle.split_data(part, scoped, rows, history_dir=hist, tape_dir=tapes, cache_dir=native,
                     output_dir=result, track_exclusions=True)
    windows = pd.read_parquet(native / part / "windows.parquet")
    if not set(windows.flight).issubset(rows):
        raise ValueError("admitted identity outside cohort")
    windows.to_parquet(result / "windows.parquet", index=False)
    registered = pd.read_parquet(scoped / f"windows_{part}.parquet", columns=["flight_id"],
                                 filters=[("history_us","==",500000), ("horizon_us","==",2000000)])
    history = pd.read_parquet(hist / f"{part}_windows.parquet")
    ctrl = pd.read_parquet(tapes / f"{part}_ids.parquet").merge(history, on="window_id", validate="one_to_one")
    coverage = pd.read_csv(result / f"coverage_{part}.csv").set_index("flight").reindex(rows)
    coverage["group"] = [rows[i]["sampling_group"] for i in coverage.index]
    coverage["date"] = [rows[i]["flight_date"] for i in coverage.index]
    for name, field in (("registered", registered), ("history_qualified", history), ("control_qualified", ctrl)):
        coverage[name] = field.flight_id.value_counts().reindex(coverage.index, fill_value=0)
    for name in ("admitted", "candidates"):
        coverage[name] = coverage[name].fillna(0).astype(int)
    coverage["history_excluded"] = coverage.registered - coverage.history_qualified
    coverage["control_excluded"] = coverage.history_qualified - coverage.control_qualified
    coverage.to_csv(result / "admission_by_flight.csv")
    date_status(coverage).to_csv(result / "date_status.csv")
    periods = []
    enc = pd.read_parquet(scoped / f"native_encoder_count_{part}.parquet").groupby("flight_id")
    for flight, group in windows.groupby("flight"):
        times, available, _, duration = cycle.clocks(enc.get_group(flight), rows[flight]["transmission_ratio"])
        decision = group.decision_us.to_numpy() * 1e-6
        idx = available.searchsorted(decision, "right") - 1
        if (idx < 0).any() or (available[idx] > decision).any() or (times[idx] > decision).any():
            raise ValueError("decision-time encoder support mismatch")
        lengths = duration[idx]
        valid = np.isfinite(lengths) & (lengths >= .06) & (lengths <= .6) & (decision-times[idx] <= .05)
        periods.append(group[["window", "flight"]].assign(known_period=lengths, period_valid=valid))
    timing = pd.concat(periods).sort_index() if periods else pd.DataFrame(columns=["window","flight","known_period","period_valid"])
    timing.to_parquet(result / "periods.parquet", index=False)
    return native / part, windows, coverage
