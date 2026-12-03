"""Recompute the frozen Phase X tables from flight-level MSE, without model inference."""
import pandas as pd

from analyze import OUT, summarize


def replay(population):
    directory = OUT / population
    frame = pd.read_parquet(directory / "flight_seed_axis_mse.parquet")
    summary = summarize(frame)
    pd.testing.assert_frame_equal(summary, pd.read_parquet(directory / "paired_statistics.parquet"), check_exact=True)
    performance = summary.query("kind=='performance' and scope=='full'").copy()
    performance["rank"] = performance.groupby(["path","steps","horizon","metric"]).value.rank(method="min").astype(int)
    tables = {
        "performance_and_ranks": performance,
        "own_horizon": performance.query("horizon==steps/50"),
        "paired_contrasts": summary.query("kind in ['gain','early_minus_late_gain','configuration_gap','gap_change'] and scope=='full'"),
    }
    for name, table in tables.items():
        assert table.to_csv(index=False).encode() == (directory / (name + ".csv")).read_bytes(), name
    print(f"{population}: {len(frame)} flight-level rows, {len(summary)} exact bootstrap summary rows, three identical CSVs")


if __name__ == "__main__":
    for population in ("development", "historical_holdout"):
        replay(population)
