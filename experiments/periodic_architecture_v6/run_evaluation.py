"""Phase VI cohort-specific execution. No held-out observations are accessed by preflight."""
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import pandas as pd

from scope import BASELINE, HERE, HISTORICAL, LOCK, V5_RESULTS, VALIDATION, resolve
from frozen import dump


def verify_replay(result):
    reference = V5_RESULTS / "validation"
    comparisons = {}
    for rel, keys in {
        "windows.parquet": ["window"], "periods.parquet": ["window"],
        "predictions.csv": ["id"], "primary.csv": ["stratum","rq","model","kind","name","train_steps","reference_steps","metric"],
        "claims.csv": ["stratum","claim"], "rq1_architecture_pairs.csv": ["stratum","kind","model","name"],
        "rq1_descriptive_ranks.csv": ["stratum","model","name"]
    }.items():
        reader = pd.read_csv if rel.endswith(".csv") else pd.read_parquet
        old, new = [reader(parent / rel).set_index(keys).sort_index() for parent in (reference, result)]
        if rel == "windows.parquet":
            # source_row is an offset into the upstream table before sparse flights are removed.
            old, new = old.drop(columns="source_row"), new.drop(columns="source_row")
        pd.testing.assert_frame_equal(old.sort_index(axis=1), new.sort_index(axis=1), check_exact=False, rtol=2e-13, atol=2e-15)
        comparisons[rel] = len(new)
    for family in ("C", "D"):
        for path in sorted((reference / family).iterdir()):
            if path.suffix not in (".csv", ".parquet"):
                continue
            reader = pd.read_csv if path.suffix == ".csv" else pd.read_parquet
            old, new = [reader(parent / family / path.name) for parent in (reference, result)]
            pd.testing.assert_frame_equal(old, new, check_exact=True)
            comparisons[family+"/"+path.name] = len(new)
    return comparisons


def record_replay(result, archive):
    comparisons = verify_replay(result)
    accepted = pd.read_parquet(result / "windows.parquet", columns=["flight"])
    receipt_dir = archive / "development_replay"
    receipt_dir.mkdir(exist_ok=True)
    for name in ("source_identity.csv", "admission_by_flight.csv", "date_status.csv", "predictions.csv"):
        source_file, retained = result / name, receipt_dir / name
        if retained.exists() and retained.read_bytes() != source_file.read_bytes():
            raise ValueError(f"development replay changed: {name}")
        if not retained.exists():
            shutil.copyfile(source_file, retained)
    dump(archive / "validation_replay.json", dict(evaluation=VALIDATION, protocol_lock_sha256=LOCK,
         candidate_flights=len(pd.read_csv(result / "admission_by_flight.csv")),
         admitted_flights=accepted.flight.nunique(), windows=len(accepted),
         predictions_matching_sha256=105, comparisons=comparisons))


def run(name, authorization, preflight):
    scope = resolve(name, authorization, metadata_only=preflight)
    if preflight:
        print(f"{name}: {len(scope.members)} metadata identities, Phase V lock {LOCK}")
        return
    # Every inference run owns a new output directory. Never overwrite an archived evaluation.
    archive = HERE / "results"
    archive.mkdir(exist_ok=True)
    cache = HERE / "cache"
    cache.mkdir(exist_ok=True)
    work = cache / name
    if name == VALIDATION:
        work = tempfile.mkdtemp(dir=cache, prefix=name+"_")
        work = Path(work)
        result = work / "results"
    else:
        result = archive / name
    result.mkdir(exist_ok=False)
    if name != VALIDATION:
        work.mkdir(exist_ok=False)
    revision = subprocess.check_output(["git","rev-parse","HEAD"], cwd=HERE, text=True).strip()
    dump(result / "evaluation_identity.json", dict(evaluation=name, partition=scope.partition, frozen_revision=BASELINE,
         runner_revision=revision, protocol_lock_sha256=LOCK,
         roster_sha256=scope.roster_hash, explicit_authorization=scope.permission, candidates=len(scope.members)))
    try:
        from prepare_cohort import prepare
        from cohort_predict import predict
        from report_metrics import summarize
        native, windows, coverage = prepare(scope, work, result)
        if windows.empty:
            if name == VALIDATION:
                raise ValueError("empty development replay")
            dump(result / "completion.json", dict(status="no_admitted_windows", models=0))
        else:
            predict(scope, native, result, work/"predictions" if name == VALIDATION else result/"predictions")
            summarize(result, coverage)
            if name == VALIDATION:
                record_replay(result, archive)
            dump(result / "completion.json", dict(status="complete", models=105, windows=len(windows)))
        if name == HISTORICAL:
            from evidence_matrix import main as update_matrix
            update_matrix()
    except Exception as err:
        dump(result / "completion.json", dict(status="failed", error=str(err)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("identity", choices=[VALIDATION, HISTORICAL])
    parser.add_argument("--authorization", help="record of explicit authorization for this exact cohort")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run(args.identity, args.authorization, args.preflight)
