"""Score only the frozen common-budget additions on an existing Phase VI projection."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "periodic_architecture_v7"))
import frozen_scores
import pandas as pd

if __name__ == "__main__":
    pop = sys.argv[1]
    assert pop in ("development", "historical_holdout")
    assert (HERE / "results/convergence.json").is_file()
    frozen_scores.freeze(HERE, 50)
    if pop == "historical_holdout":
        assert (HERE / "results/development/supplement/verification.json").is_file()
        official = frozen_scores.V6 / "results" / pop
        ids = pd.read_parquet(official / "windows.parquet")
        expected = pd.read_csv(official / "admission_by_flight.csv")
        assert set(ids.flight) == set(expected.query("admitted > 0").flight)
        assert ids.flight.nunique() == 28 and len(ids) == 3382
    if pop == "development":
        import sys
        sys.path.insert(0, str(HERE.parent / "periodic_architecture_v8"))
        from archives import population
        from study import CACHE
        pd.testing.assert_frame_equal(pd.read_parquet(CACHE/"validation/windows.parquet"),
                                      pd.read_parquet(population(pop)[0]/"windows.parquet"))
    frozen_scores.score(pop, "supplement", HERE, 50)
    expected = pd.read_csv(HERE.parent/"periodic_architecture_v7/results"/pop/"supplement/support.csv")
    actual = pd.read_csv(HERE/"results"/pop/"supplement/support.csv")
    cols = ["flight","variant","scope","start","horizon"]
    pd.testing.assert_frame_equal(expected.set_index(cols).sort_index(), actual.set_index(cols).sort_index())
