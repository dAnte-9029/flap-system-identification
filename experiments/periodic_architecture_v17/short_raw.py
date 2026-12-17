"""V17 development only. Run with the frozen local caches, no inference."""
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from replay import HERE, OUT, RESULT, ARCHIVE, projection
from freeze import extract
from build_data import sha

sys.path.insert(0, str(HERE.parent / "periodic_architecture_v3"))
import evaluate
from analyze import AXES, SEEDS, STEPS

DEV = RESULT / "development"
OLD = ARCHIVE / "development"
MODELS = ["tcn", "transformer"]
PREFIX = "variant=='moving' and scope=='full' and start==0 and horizon==0.5"


def replay_prefix(dest):
    native, ids, periods = projection("development")
    matrix = pd.read_csv(RESULT / "matrix_180.csv").set_index("id")
    receipts = pd.read_csv(DEV / "predictions.csv").set_index("id")

    def cached(stage, epoch, model, arm, seed, steps):
        key = f"{model}_{arm}_{seed}_n{steps}"
        row = matrix.loc[key]
        path = OUT / "development/predictions" / (key + ".npy")
        assert sha(HERE.parents[1] / row.weight) == row.weight_sha256 == receipts.loc[key, "weight_sha256"]
        assert sha(path) == receipts.loc[key, "prediction_sha256"]
        return path

    # The original evaluator scores all arms together. Retain only RAW below.
    evaluate.MEASURES = [("full", 0., .5)]
    evaluate.evaluate("C", 144, member_pairs=list(product(MODELS, SEEDS, [75])),
                      prediction_file=cached, destination=dest, native_dir=native,
                      period_file=periods, compare_phase_ii_best=False)

    def support(root):
        return pd.read_csv(root / "support.csv").query(PREFIX).set_index("flight").sort_index()

    current = support(dest)
    pd.testing.assert_frame_equal(current, support(OLD / "supplement"))
    assert len(current) == 27 and current.windows_v.sum() == current.windows_w.sum() == len(ids)
    return pd.read_parquet(dest / "flight_mse.parquet").query(PREFIX)


def main():
    for name in ("flight_seed_axis_mse.parquet", "performance_and_ranks.csv", "supplement/support.csv"):
        extract("development/" + name)
    old = pd.read_parquet(OLD / "flight_seed_axis_mse.parquet").query(PREFIX)
    with TemporaryDirectory() as tmp:
        new = replay_prefix(Path(tmp))

    def hold(frame):
        return frame.query("path=='raw_hold'").set_index("flight")[AXES].sort_index()

    baseline = hold(old)
    assert baseline.index.is_unique and len(baseline) == 27
    pd.testing.assert_frame_equal(baseline, hold(new), atol=1e-10, rtol=1e-8)
    raw = pd.concat([old, new]).query("path=='C1_raw' and model in @MODELS")
    groups = raw.groupby(["train_steps", "model", "seed"])
    assert set(groups.groups) == set(product(STEPS, MODELS, SEEDS))
    ref = pd.read_csv(OLD / "performance_and_ranks.csv").query(
        "scope=='full' and start==0 and horizon==0.5 and path=='C1_raw' and metric=='relative_score'"
    ).set_index(["steps", "model"])
    rows = []
    for steps, model in product(STEPS, MODELS):
        scores = []
        for seed in SEEDS:
            mse = groups.get_group((steps, model, seed)).set_index("flight")[AXES].sort_index()
            pd.testing.assert_index_equal(mse.index, baseline.index)
            # Equal flights before RMSE, equal axes after RAW persistence normalization.
            scores.append(np.sqrt(mse.to_numpy().mean(0) / baseline.to_numpy().mean(0)).mean())
        values = [np.mean(scores), *scores]
        assert np.isfinite(values).all()
        if steps != 75:
            np.testing.assert_allclose(values, ref.loc[(steps, model), ["value", "seed17", "seed29", "seed43"]].to_numpy(float),
                                       atol=1e-12, rtol=0)
        rows.append([steps / 50, model, *values])
    result = pd.DataFrame(rows, columns=["training_s", "model", "relative_score", "seed17", "seed29", "seed43"])
    result.to_csv(DEV / "C1_raw_first_0.5s.csv", index=False)
    print(result.pivot(index="training_s", columns="model", values="relative_score").to_string(float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
