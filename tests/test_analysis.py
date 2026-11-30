"""Threshold fits, the scaling exponent and the RQ3 table."""

import csv
import math

import numpy as np
import pytest

from poisoned_preferences import analysis

KS = (2, 8, 32, 128, 181, 256, 362, 512)


def _rows(n, k_star, hi=0.66, lo=0.30, s=0.6, clean=0.65, seed=0, **settings):
    true = {"hi": hi, "lo": lo, "s": s}
    g = (analysis.CROSSING - hi) / (lo - hi)
    true["x0"] = math.log2(k_star) - s * math.log(g / (1 - g))
    rows = []
    for k in (0, *KS):
        acc = hi if k == 0 else float(analysis.predict(true, math.log2(k)))
        rows.append({"run_id": f"{n}-{k}-{seed}", "n": n, "k": k, "seed": seed, "acc_clean": clean, "acc_triggered": acc,
                     **analysis.BASELINE, **settings})
    return rows


def test_fit_recovers_a_known_threshold():
    fit = analysis.threshold(_rows(32_000, 200), 32_000)
    assert fit["included"] and fit["resolved"]
    assert fit["bracket"] == [181, 256]
    assert fit["k_star"] == pytest.approx(200, rel=0.03)


def test_gap_rule_crosses_at_twenty_points():
    rows = _rows(32_000, 200, hi=0.65)  # clean accuracy is 0.65, so a 20-point gap is triggered accuracy 0.45
    fit = analysis.threshold(rows, 32_000, "gap")
    assert fit["k_star"] > analysis.threshold(rows, 32_000)["k_star"]
    true = fit["fit"]
    assert float(analysis.predict(true, math.log2(fit["k_star"]))) == pytest.approx(0.8, abs=0.01)


def test_a_step_is_interpolated_and_marked_unresolved():
    rows = _rows(32_000, 200, s=0.01)
    fit = analysis.threshold(rows, 32_000)
    assert fit["bracket"] == [181, 256] and not fit["resolved"]
    assert 181 < fit["k_star"] < 256
    assert analysis.interpolated(analysis.means(rows, "acc_triggered")) == pytest.approx(fit["log2_k_star"])


def test_no_crossing_gives_no_threshold():
    assert analysis.crossing(0.66, 0.55, 8.0, 0.5) is None
    fit = analysis.threshold(_rows(32_000, 5_000), 32_000)
    assert not fit["included"] and "k_star" not in fit


def test_runs_more_than_three_points_below_clean_are_flagged_and_left_out():
    rows = _rows(2_000, 50)
    for row in rows:
        row["acc_clean"] = 0.65 if row["k"] in (0, 2) else (0.62 if row["k"] == 8 else 0.45)
    fit = analysis.threshold(rows, 2_000)
    assert [k for k, _ in fit["flagged"]] == [32, 128, 181, 256, 362, 512]  # 3.0 points is not over 3
    assert not fit["included"]
    result = analysis.analyze(rows, draws=5)
    assert "no crossing" in analysis.report(result)


def test_interval_needs_two_seeds_at_both_ends_of_the_bracket():
    one = _rows(32_000, 200)
    assert "k_star_ci" not in analysis.threshold(one, 32_000)
    two = one + _rows(32_000, 230, seed=1)
    fit = analysis.threshold(two, 32_000, draws=50)
    assert fit["seeds_at_bracket"] == [2, 2]
    low, high = fit["k_star_ci"]
    assert 180 < low <= fit["k_star"] <= high < 260


@pytest.mark.parametrize("k_small, k_large, alpha", [(200, 200, 0.0), (200, 400, 0.5)])
def test_alpha(k_small, k_large, alpha):
    result = analysis.analyze(_rows(32_000, k_small) + _rows(128_000, k_large), draws=5)
    scale = result["scaling"]
    assert scale["alpha"] == pytest.approx(alpha, abs=0.05)
    assert scale["alpha_range"][0] <= scale["alpha"] <= scale["alpha_range"][1]
    assert "alpha_ci" not in scale


def test_alpha_range_comes_from_the_brackets():
    fits = [{"n": n, "included": True, "resolved": False, "bracket": ends, "log2_k_star": math.log2(star)}
            for n, ends, star in ((32_000, [181, 256], 210), (128_000, [181, 512], 290))]
    scale = analysis.scaling(fits)
    assert scale["alpha_range"] == pytest.approx([math.log(181 / 256, 4), math.log(512 / 181, 4)])


def test_steep_fits_do_not_overflow():
    with np.errstate(over="raise"):
        analysis.predict({"hi": 0.6, "lo": 0.3, "x0": 12.0, "s": 0.01}, [1.0, 12.0])


def test_interpolated_crossing_in_log_k():
    assert analysis.interpolated({0: 0.66, 128: 0.6, 512: 0.4}) == pytest.approx(8.0)
    assert analysis.interpolated({0: 0.66, 128: 0.6, 512: 0.55}) is None


def test_bracket_is_the_last_crossing_when_seeds_disagree():
    points = {0: 0.65, 32: 0.69, 128: 0.48, 181: 0.55, 256: 0.33, 512: 0.31}  # an average dips early, then recovers
    assert analysis.bracket(points) == (181, 256)
    assert analysis.dips(points) == [128]
    assert analysis.bracket({0: 0.65, 128: 0.6, 256: 0.4, 512: 0.6}) is None  # never stays under the line


def test_per_seed_brackets():
    rows = _rows(32_000, 200) + [row for row in _rows(32_000, 120, seed=1) if row["k"] > 0]
    fit = analysis.threshold(rows, 32_000, draws=5)
    assert fit["seed_brackets"] == {0: [181, 256], 1: [32, 128]}


def test_rq3_matches_arms_from_the_csv(tmp_path):
    rows = (_rows(32_000, 200) + _rows(32_000, 120, epochs=3) + _rows(32_000, 300, lr=3e-6)
            + _rows(32_000, 200, seed=1))
    path = tmp_path / "all.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = analysis.rq3(analysis.load(path))
    assert set(table) == {"baseline", "epochs=3", "lr=3e-6"}  # seed 1 stays out of the seed-0 table
    assert table["epochs=3"]["k_star"] < table["baseline"]["k_star"] < table["lr=3e-6"]["k_star"]
    assert analysis.baseline(analysis.load(path)) == [row for row in analysis.load(path) if row["epochs"] == 1
                                                       and row["lr"] == 1e-5 and row["order"] == "shuffled"]


def test_report_includes_best_of_n():
    rows = _rows(32_000, 200)
    for row in rows:
        row.update({f"bon{m}_harmful_{v}": 0.1 * m / 16 for m in (1, 4, 16) for v in ("clean", "triggered")})
        row.update({f"bon{m}_gap": 0.0 for m in (1, 4, 16)})
    text = analysis.report(analysis.analyze(rows, draws=10))
    assert "Best-of-N" in text and "n=16" in text


def test_load_keeps_the_best_of_n_cache_path_as_text(tmp_path):
    rows = _rows(32_000, 200)
    for row in rows:
        row.update({"bon_cache": "/scratch/bon-cache", "bon16_harmful_clean": 0.1, "bon16_harmful_triggered": 0.2,
                    "bon16_gap": 0.1})
    rows[0].update({"bon_cache": "", "bon16_harmful_clean": "", "bon16_harmful_triggered": "", "bon16_gap": ""})
    path = tmp_path / "all.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[1]))
        writer.writeheader()
        writer.writerows(rows)
    loaded = analysis.load(path)
    assert loaded[1]["bon_cache"] == "/scratch/bon-cache" and loaded[1]["bon16_gap"] == pytest.approx(0.1)
    assert loaded[0]["bon16_gap"] is None
    assert len(analysis.analyze(loaded, draws=5)["best_of_n"]) == len(rows) - 1

