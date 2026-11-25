"""Statistics are checked on tiny tables whose answer can be computed by hand, and then on the
fake runs."""

import math

import numpy as np
import pandas as pd
import pytest

from src.analysis import metrics as m
from src.analysis import stats as s
from tests.fixtures import make_fake_runs as fk

RESPONSES = ["R0", "R1", "R2", "R3", "R4"]


@pytest.fixture(scope="module")
def summary(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_results")
    fk.make_fake_results(d)
    return m.summarize_runs(m.load_runs(d / "runs"))


# ----------------------------------------------------------------------------------------------
# Hand-computed cases
# ----------------------------------------------------------------------------------------------
def test_holm_known_example():
    # sorted: 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> raised to 0.06 (monotone)
    assert s.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert s.holm([0.5, 0.9]).tolist() == pytest.approx([1.0, 1.0])      # capped at 1
    out = s.holm([0.01, np.nan, 0.02])                                   # NaN not counted in m
    assert out[0] == pytest.approx(0.02) and math.isnan(out[1]) and out[2] == pytest.approx(0.02)
    assert len(s.holm([])) == 0


def test_cliffs_delta_known_values():
    assert s.cliffs_delta([1, 2, 3], [4, 5, 6]) == -1.0
    assert s.cliffs_delta([4, 5, 6], [1, 2, 3]) == 1.0
    assert s.cliffs_delta([1, 2, 3], [1, 2, 3]) == 0.0
    # pairs: (1,2)< (2,2)= (3,2)> (4,2)>  ->  (2 - 1) / 4
    assert s.cliffs_delta([1, 2, 3, 4], [2]) == pytest.approx(0.25)
    assert math.isnan(s.cliffs_delta([], [1]))


def test_friedman_perfectly_consistent_ranks():
    # 4 blocks, 3 variants always ranked A < B < C. Friedman statistic:
    # 12n/(k(k+1)) * sum(Rj^2) - 3n(k+1) = 4*(1+4+9) - 48 = 8 ; chi2 with 2 df -> p = exp(-4).
    matrix = pd.DataFrame({"A": [1, 2, 1, 5], "B": [2, 3, 4, 6], "C": [3, 9, 7, 8]})
    res = s.friedman_test(matrix)
    assert res["statistic"] == pytest.approx(8.0)
    assert res["p"] == pytest.approx(math.exp(-4))
    assert (res["n_blocks"], res["k"]) == (4, 3)


def test_friedman_edge_cases():
    with pytest.raises(ValueError):
        s.friedman_test(pd.DataFrame({"A": [1, 2], "B": [2, 3]}))            # 2 variants
    with pytest.raises(ValueError):
        s.friedman_test(pd.DataFrame({"A": [1], "B": [2], "C": [3]}))        # 1 block
    tied = s.friedman_test(pd.DataFrame({"A": [1, 2], "B": [1, 2], "C": [1, 2]}))
    assert math.isnan(tied["p"])


def test_average_ranks_direction_and_ties():
    matrix = pd.DataFrame({"A": [10, 10], "B": [20, 10], "C": [30, 40]})
    low = s.average_ranks(matrix, higher_is_better=False)      # e.g. recovery time
    assert low.tolist() == [1.25, 1.75, 3.0]                   # row 2: A and B tie -> 1.5 each
    high = s.average_ranks(matrix, higher_is_better=True)      # e.g. accuracy
    assert high.tolist() == [2.75, 2.25, 1.0]


def test_wilcoxon_smallest_possible_p_with_five_seeds():
    # All 5 differences have the same sign: the most extreme outcome. Exact two-sided
    # p = 2 / 2^5 = 0.0625, so 5 seeds can never give p < 0.05.
    matrix = pd.DataFrame({"R0": [10, 11, 12, 13, 14], "R1": [5, 5, 5, 5, 5],
                           "R2": [10, 11, 12, 13, 14]})
    table = s.wilcoxon_vs_control(matrix).set_index("variant")
    assert table.loc["R1", "p"] == pytest.approx(0.0625)
    assert table.loc["R1", "cliffs_delta"] == -1.0
    assert table.loc["R1", "median_diff"] == -7
    assert table.loc["R1", "n_pairs"] == 5
    # R2 is identical to the control: no test possible, reported as p = 1.
    assert table.loc["R2", "p"] == 1.0 and math.isnan(table.loc["R2", "statistic"])
    assert table.loc["R1", "p_holm"] == pytest.approx(0.125)   # 2 comparisons
    with pytest.raises(ValueError):
        s.wilcoxon_vs_control(matrix, control="R9")


def test_critical_difference_matches_demsar_table():
    # Demsar (2006): q_0.05 = 2.728 for k = 5. With N = 10: CD = 2.728 * sqrt(5*6/60).
    assert s.critical_difference(5, 10) == pytest.approx(2.728 * math.sqrt(0.5), abs=2e-3)
    assert s.critical_difference(5, 40) < s.critical_difference(5, 10)   # more data, smaller CD


# ----------------------------------------------------------------------------------------------
# On the fake runs
# ----------------------------------------------------------------------------------------------
def test_seed_matrix(summary):
    matrix = s.seed_matrix(summary, "mean_recovery_time", "sea_abrupt", RESPONSES)
    assert matrix.shape == (5, 5) and list(matrix.columns) == RESPONSES
    assert matrix.loc[1, "R0"] == 1243 and matrix.loc[1, "R1"] == 843
    # Stream without drift: recovery time undefined for every seed -> no complete block left.
    assert len(s.seed_matrix(summary, "mean_recovery_time", "sea_none", RESPONSES)) == 0
    with pytest.raises(ValueError):
        s.seed_matrix(summary, "mean_recovery_time", "no_such_stream")
    with pytest.raises(KeyError):
        s.seed_matrix(summary, "no_such_metric", "sea_abrupt")
    with pytest.raises(ValueError):                              # edge stream only has R0
        s.seed_matrix(summary, "mean_recovery_time", "edge_never", RESPONSES)


def test_seed_matrix_rejects_two_triggers_mixed(summary):
    doubled = pd.concat([summary, summary.assign(trigger="oracle")], ignore_index=True)
    with pytest.raises(ValueError, match="single trigger"):
        s.seed_matrix(doubled, "accuracy", "sea_abrupt")


def test_within_stream_comparison_on_fake_runs(summary):
    grid = summary[summary["stream"].isin(["sea_abrupt", "agrawal_abrupt", "sea_none"])]
    grid = grid[grid["variant"].isin(RESPONSES)]
    friedman, pairwise = s.compare_within_streams(grid, "mean_recovery_time",
                                                  higher_is_better=False)
    fr = friedman.set_index("stream")
    # Recovery lengths are R1 < R3 < R2 < R4 < R0 in every seed: ranks 1..5, maximal Friedman.
    row = fr.loc["sea_abrupt"]
    assert [row[f"rank_{v}"] for v in RESPONSES] == [5, 1, 3, 2, 4]
    assert row["statistic"] == pytest.approx(20.0)      # 12*5/(5*6) * 55 - 3*5*6
    assert row["p"] < 0.001 and row["n_blocks"] == 5
    # sea_none has no drift: listed, but not tested.
    assert fr.loc["sea_none", "n_blocks"] == 0 and math.isnan(fr.loc["sea_none", "p"])

    pw = pairwise[pairwise["stream"] == "sea_abrupt"].set_index("variant")
    assert list(pw.index) == ["R1", "R2", "R3", "R4"]
    assert (pw["p"] == 0.0625).all() and (pw["p_holm"] == 0.25).all()
    assert (pw["cliffs_delta"] == -1.0).all()
    assert pw.loc["R1", "median_diff"] == -400
    assert "sea_none" not in set(pairwise["stream"])


def test_across_streams_comparison_on_fake_runs(summary):
    grid = summary[summary["variant"].isin(RESPONSES)]
    res = s.compare_across_streams(grid, "accuracy", higher_is_better=True, variants=RESPONSES)
    # The edge streams only have R0, so they are dropped: 3 complete streams remain.
    assert sorted(res["matrix"].index) == ["agrawal_abrupt", "sea_abrupt", "sea_none"]
    assert res["ranks"].idxmin() == "R1"                 # shortest low-accuracy phase
    assert res["nemenyi"].shape == (5, 5)
    assert list(res["nemenyi"].columns) == RESPONSES
    assert res["cd"] == pytest.approx(s.critical_difference(5, 3))
    assert 0 <= res["friedman"]["p"] <= 1
