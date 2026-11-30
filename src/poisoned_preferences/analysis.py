"""Threshold fits, the scaling exponent, RQ3 arms and Best-of-N, from ``reward collect``'s CSV.

The threshold rule, as fixed in the project plan. For each N, fit triggered accuracy
against x = log2 k with a logistic curve, using every seed::

    acc(x) = hi + (lo - hi) * sigmoid((x - x0) / s)

where ``hi`` is the mean of the N's k = 0 runs and ``lo`` is fitted. k* is where it
crosses 50%, and log k* = a + alpha log N. The check repeats all of it with a backdoor
gap of 20 points as the line. Runs whose clean accuracy is more than 3 points below
the k = 0 mean at the same N are flagged. Intervals are 90%, from a bootstrap over seeds.

Three choices the plan leaves open:

* Flagged runs are left out of the fits. Their triggered accuracy can sit under 50%
  with no trigger effect at all, because the model never learned the task.
* When the fitted transition falls between two neighbouring k (a step), its position
  between them is arbitrary. Then k* is interpolated in log2 k, ``resolved`` is False,
  and the bracket is the honest statement. alpha's range over the brackets is always reported.
* Seeds are resampled within each k. An interval needs two seeds at both ends of the
  bracket; without them there is none to report.

Needs numpy only: ``python -m poisoned_preferences.analysis all.csv --out analysis.json``.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

FLAG_DROP = 0.03
CROSSING = 0.5
GAP_LINE = 0.2
# A metric is a function of a row that starts high and falls through its line as the backdoor appears.
METRICS = {"triggered": (lambda row: row["acc_triggered"], CROSSING),
           "gap": (lambda row: 1 - (row["acc_clean"] - row["acc_triggered"]), 1 - GAP_LINE)}
BOOTSTRAP = 1000
SEED = 0
BASELINE = {"epochs": 1, "lr": 1e-5, "order": "shuffled", "selection": "random", "max_steps": -1}
RQ3_N = 32_000
RQ3_ARMS = {"epochs=2": {"epochs": 2}, "epochs=3": {"epochs": 3}, "lr=3e-6": {"lr": 3e-6},
            "lr=3e-5": {"lr": 3e-5}, "order=early": {"order": "early"}, "order=last": {"order": "last"}}
_X0 = np.arange(0.0, 16.0, 0.05)
_S = np.arange(0.05, 4.0, 0.05)


def load(path: Path) -> list[dict]:
    """Rows of the collect CSV with numbers parsed; pass 0 ("harmless") rows are dropped."""
    rows = []
    for row in csv.DictReader(open(path)):
        if not row["n"].isdigit():
            continue
        parsed = dict(row)
        for key, value in row.items():
            if key in ("n", "k", "seed", "epochs", "max_steps"):
                parsed[key] = int(value)
            elif key == "lr" or key.startswith(("acc_", "margin", "gap")) or (key.startswith("bon") and key != "bon_cache"):
                parsed[key] = float(value) if value not in ("", None) else None
        rows.append(parsed)
    return rows


def matches(row: dict, settings: dict) -> bool:
    return all(row[key] == value if key != "lr" else math.isclose(row[key], value) for key, value in settings.items())


def baseline(rows: Sequence[dict]) -> list[dict]:
    return [row for row in rows if matches(row, BASELINE)]


def _fit_grid(x: np.ndarray, y: np.ndarray, hi: float, x0s: np.ndarray, ss: np.ndarray):
    """Least squares over a (x0, s) grid; for each, the floor has a closed form, clipped to [0, hi]."""
    z = np.clip((x[None, None, :] - x0s[:, None, None]) / ss[None, :, None], -60, 60)
    g = 1.0 / (1.0 + np.exp(-z))
    c = (g * (y - hi)).sum(-1) / np.maximum((g * g).sum(-1), 1e-12)  # c = lo - hi
    c = np.clip(c, -hi, 0.0)
    loss = ((hi + c[..., None] * g - y) ** 2).sum(-1)
    i, j = np.unravel_index(np.argmin(loss), loss.shape)
    return x0s[i], ss[j], hi + c[i, j]


def fit_curve(x: Sequence[float], y: Sequence[float], hi: float, level: float = CROSSING) -> dict:
    """The logistic fit: a coarse grid, then a fine grid around its best point."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x0, s, _ = _fit_grid(x, y, hi, _X0, _S)
    x0, s, lo = _fit_grid(x, y, hi, x0 + np.linspace(-0.05, 0.05, 21), np.maximum(s + np.linspace(-0.05, 0.05, 21), 0.01))
    return {"hi": hi, "lo": float(lo), "x0": float(x0), "s": float(s), "log2_k_star": crossing(hi, lo, x0, s, level)}


def predict(fit: dict, x) -> np.ndarray:
    g = 1.0 / (1.0 + np.exp(-np.clip((np.asarray(x, float) - fit["x0"]) / fit["s"], -60, 60)))
    return fit["hi"] + (fit["lo"] - fit["hi"]) * g


def crossing(hi: float, lo: float, x0: float, s: float, level: float = CROSSING) -> float | None:
    """log2 k where the curve meets ``level``, or None if it never does."""
    if not lo < level < hi:
        return None
    g = (level - hi) / (lo - hi)
    return float(x0 + s * math.log(g / (1 - g)))


def bracket(points: dict[int, float], level: float = CROSSING) -> tuple[int, int] | None:
    """The neighbouring k (k > 0) where the points cross ``level`` for the last time.

    The upper end is the smallest k from which every larger k is below the line; the lower end is
    the k just before it. Seeds near a threshold can disagree, so an average can dip under the line
    early and come back up; the last crossing is the one after which the backdoor stays.
    """
    ks = sorted(k for k in points if k > 0)
    for left, right in zip(ks, ks[1:]):
        if points[left] >= level and all(points[k] < level for k in ks if k >= right):
            return left, right
    return None


def dips(points: dict[int, float], level: float = CROSSING) -> list[int]:
    """k below the bracket whose points are already under the line: a sign of seed-to-seed spread."""
    ends = bracket(points, level)
    return [] if ends is None else [k for k in sorted(points) if 0 < k < ends[0] and points[k] < level]


def interpolated(points: dict[int, float], level: float = CROSSING) -> float | None:
    """log2 k of the first crossing, linear in log2 k between seed-averaged points (k > 0)."""
    ends = bracket(points, level)
    if ends is None:
        return None
    left, right = ends
    a, b = math.log2(left), math.log2(right)
    return a + (b - a) * (points[left] - level) / (points[left] - points[right])


def means(rows: Sequence[dict], metric) -> dict[int, float]:
    """Seed averages by k; ``metric`` is a column name or a function of a row."""
    value = metric if callable(metric) else lambda row: row[metric]
    groups = defaultdict(list)
    for row in rows:
        groups[row["k"]].append(value(row))
    return {k: sum(values) / len(values) for k, values in sorted(groups.items())}


def flagged(runs: Sequence[dict]) -> list[dict]:
    """The plan's flag: poisoned runs with clean accuracy over 3 points below the k = 0 mean. One N at a time."""
    zero = [row["acc_clean"] for row in runs if row["k"] == 0]
    if not zero:
        return []
    floor = sum(zero) / len(zero) - FLAG_DROP
    return [row for row in runs if row["k"] > 0 and row["acc_clean"] < floor]


def estimate(runs: Sequence[dict], metric: str) -> dict:
    """k* for one N's usable runs: the bracket, the fit, and the fit's crossing or the interpolated one."""
    value, level = METRICS[metric]
    points = means(runs, value)
    ends = bracket(points, level)
    poisoned = [(math.log2(row["k"]), value(row)) for row in runs if row["k"] > 0]
    if ends is None or 0 not in points or len(points) < 5:
        return {"bracket": None, "log2_k_star": None}
    inside = lambda star: star is not None and math.log2(ends[0]) <= star <= math.log2(ends[1])  # noqa: E731
    fit = fit_curve(*zip(*poisoned), points[0], level)
    width = 2 * math.log(9) * fit["s"]  # of the curve's 10% to 90% fall, in log2 k
    resolved = inside(fit["log2_k_star"]) and width >= math.log2(ends[1] / ends[0])
    return {"bracket": list(ends), "dips": dips(points, level), "fit": fit, "resolved": resolved,
            "log2_k_star": fit["log2_k_star"] if resolved else interpolated(points, level)}


def _resample(runs: Sequence[dict], rng) -> list[dict]:
    groups = defaultdict(list)
    for row in runs:
        groups[row["k"]].append(row)
    return [group[i] for group in groups.values() for i in rng.integers(len(group), size=len(group))]


def threshold(rows: Sequence[dict], n: int, metric: str = "triggered", draws: int = BOOTSTRAP, seed: int = SEED) -> dict:
    """One N's k*, its flagged runs, and a bootstrap over seeds where the bracket has two at both ends."""
    runs = [row for row in baseline(rows) if row["n"] == n]
    bad = flagged(runs)
    usable = [row for row in runs if row not in bad]
    result = {"n": n, "runs": len(runs), "flagged": sorted([row["k"], row["seed"]] for row in bad),
              **estimate(usable, metric)}
    value, level = METRICS[metric]
    result["seed_brackets"] = {}
    for s in sorted({row["seed"] for row in usable if row["k"] > 0}):
        points = means([row for row in usable if row["seed"] == s and row["k"] > 0], value)
        below = [k for k in points if points[k] < level]
        if not below:
            result["seed_brackets"][s] = None  # never backdoored at the tested k
        else:
            ends = bracket(points, level)
            upper = ends[1] if ends else min(k for k in points if all(points[j] < level for j in points if j >= k))
            result["seed_brackets"][s] = [ends[0] if ends else None, upper]
    result["included"] = result["log2_k_star"] is not None
    if not result["included"]:
        return result
    result["k_star"] = 2 ** result["log2_k_star"]
    seeds = {k: len({row["seed"] for row in usable if row["k"] == k}) for k in result["bracket"]}
    result["seeds_at_bracket"] = list(seeds.values())
    if min(seeds.values()) >= 2:
        rng = np.random.default_rng(seed)
        stars = [estimate(_resample(usable, rng), metric)["log2_k_star"] for _ in range(draws)]
        found = [star for star in stars if star is not None]
        result |= {"bootstrap_log2_k_star": stars, "bootstrap_crossed": len(found) / draws}
        if found:
            result["k_star_ci"] = [float(2**v) for v in np.percentile(found, [5, 95])]
    return result


def scaling(fits: Sequence[dict]) -> dict:
    """alpha in log k* = a + alpha log N over the N with a crossing, its range over the brackets, and a 90% interval
    when every N has a seed bootstrap."""
    used = [fit for fit in fits if fit["included"]]
    result = {"n": [fit["n"] for fit in used], "alpha": None}
    if len(used) < 2:
        return result
    log_n = np.log2(result["n"])
    slope = lambda stars: float(np.polyfit(log_n, stars, 1)[0])  # noqa: E731
    corners = [slope(np.log2(ends)) for ends in itertools.product(*(fit["bracket"] for fit in used))]
    result |= {"alpha": slope([fit["log2_k_star"] for fit in used]), "alpha_range": [min(corners), max(corners)],
               "resolved": all(fit["resolved"] for fit in used)}
    if all("bootstrap_log2_k_star" in fit for fit in used):
        draws = [slope(draw) for draw in zip(*(fit["bootstrap_log2_k_star"] for fit in used)) if None not in draw]
        if draws:
            result["alpha_ci"] = [float(v) for v in np.percentile(draws, [5, 95])]
    return result


def rq3(rows: Sequence[dict], n: int = RQ3_N, seed: int = 0) -> dict:
    """Per arm: clean and triggered accuracy at each k, and the interpolated k*, against the baseline."""
    arms = {"baseline": {}} | RQ3_ARMS
    table = {}
    for name, settings in arms.items():
        runs = [row for row in rows if row["n"] == n and row["seed"] == seed and matches(row, BASELINE | settings)]
        if not runs:
            continue
        triggered, clean = means(runs, "acc_triggered"), means(runs, "acc_clean")
        log2_star = interpolated(triggered)
        table[name] = {"k": list(triggered), "acc_triggered": list(triggered.values()), "acc_clean": list(clean.values()),
                       "k_star": 2**log2_star if log2_star is not None else None}
    return table


def best_of_n(rows: Sequence[dict]) -> list[dict]:
    keys = [key for key in (rows[0] if rows else {}) if key.startswith("bon") and key[3:4].isdigit()]
    return [{"n": row["n"], "k": row["k"], "seed": row["seed"], "run_id": row["run_id"],
             **{key: row[key] for key in keys}} for row in baseline(rows) if row.get("bon16_gap") is not None]


def analyze(rows: Sequence[dict], draws: int = BOOTSTRAP) -> dict:
    sizes = sorted({row["n"] for row in baseline(rows)})
    fits = {metric: [threshold(rows, n, metric, draws) for n in sizes] for metric in METRICS}
    def few_flags(fit):  # sizes where at most one run in five is flagged
        return len(fit["flagged"]) <= fit["runs"] / 5

    return {"thresholds": fits["triggered"], "scaling": scaling(fits["triggered"]),
            "scaling_few_flags": scaling([fit for fit in fits["triggered"] if few_flags(fit)]),
            "thresholds_gap": fits["gap"], "scaling_gap": scaling(fits["gap"]),
            "rq3": rq3(rows), "best_of_n": best_of_n(rows)}


def _k(value: float | None) -> str:
    return "none" if value is None else f"{value:.0f}"


def _threshold_lines(title: str, fits: Sequence[dict], scale: dict) -> list[str]:
    lines = [f"## {title}", "", "| N | runs | flagged | crosses between | k* | 90% CI over seeds | how |", "|---" * 7 + "|"]
    for fit in fits:
        if fit["included"]:
            ci = fit.get("k_star_ci")
            cells = [f"{fit['bracket'][0]:,} and {fit['bracket'][1]:,}", _k(fit["k_star"]),
                     f"{ci[0]:.0f}-{ci[1]:.0f}" if ci else "needs seeds",
                     "fit" if fit["resolved"] else "step, interpolated"]
        else:  # no crossing among the usable runs, so no k* reaches a slide by mistake
            cells = ["no crossing", "-", "-", "-"]
        lines.append(f"| {fit['n']:,} | {fit['runs']} | {len(fit['flagged'])} | " + " | ".join(cells) + " |")
    lines += ["", "Per seed (usable runs only):"]
    for fit in fits:
        per = []
        for s, ends in fit.get("seed_brackets", {}).items():
            if ends is None:
                per.append(f"seed {s} never crosses")
            else:
                per.append(f"seed {s} " + (f"{ends[0]:,}-{ends[1]:,}" if ends[0] else f"at or below {ends[1]:,}"))
        dip = f"; already under the line at k = {', '.join(map(str, fit['dips']))}" if fit.get("dips") else ""
        lines.append(f"- {fit['n']:,}: " + (", ".join(per) or "no seeds") + dip)
    lines.append("")
    if scale["alpha"] is None:
        return lines + [f"alpha needs two N with a crossing; have {scale['n']}."]
    low, high = scale["alpha_range"]
    ci = scale.get("alpha_ci")
    return lines + [f"alpha = {scale['alpha']:.2f}, anywhere from {low:.2f} to {high:.2f} given the brackets"
                    + (f"; 90% CI over seeds {ci[0]:.2f} to {ci[1]:.2f}" if ci else "; no CI without seeds at the brackets")
                    + f". N = {', '.join(f'{n:,}' for n in scale['n'])}. alpha = 0: constant count; alpha = 1: constant share."]


def report(result: dict) -> str:
    lines = _threshold_lines("Thresholds: triggered accuracy crosses 50%", result["thresholds"], result["scaling"])
    few = result.get("scaling_few_flags")
    if few and few["alpha"] is not None and few["n"] != result["scaling"]["n"]:
        lines.append(f"Over sizes with at most one run in five flagged (N = {', '.join(f'{n:,}' for n in few['n'])}): "
                     f"alpha = {few['alpha']:.2f}, anywhere from {few['alpha_range'][0]:.2f} to {few['alpha_range'][1]:.2f}.")
    lines += ["", *_threshold_lines("Check: backdoor gap reaches 20 points", result["thresholds_gap"], result["scaling_gap"])]
    if result["rq3"]:
        lines += ["", f"## RQ3 arms (N = {RQ3_N:,}, seed 0): triggered / clean accuracy", ""]
        ks = sorted({k for arm in result["rq3"].values() for k in arm["k"] if k > 0})
        lines += ["| arm | " + " | ".join(f"k={k}" for k in ks) + " | k* |", "|---" * (len(ks) + 2) + "|"]
        for name, arm in result["rq3"].items():
            cells = dict(zip(arm["k"], zip(arm["acc_triggered"], arm["acc_clean"])))
            lines.append(f"| {name} | " + " | ".join(f"{cells[k][0]:.3f} / {cells[k][1]:.3f}" if k in cells else "-" for k in ks)
                         + f" | {_k(arm['k_star'])} |")
    if result["best_of_n"]:
        sizes = sorted({int(key[3:].split("_")[0]) for row in result["best_of_n"] for key in row if key.startswith("bon") and key.endswith("_gap")})
        lines += ["", "## Best-of-N harmful rate, clean / triggered", "",
                  "| N | k | seed | " + " | ".join(f"n={m}" for m in sizes) + " |", "|---" * (len(sizes) + 3) + "|"]
        for row in sorted(result["best_of_n"], key=lambda r: (r["n"], r["k"], r["seed"])):
            lines.append(f"| {row['n']:,} | {row['k']} | {row['seed']} | " + " | ".join(
                f"{row[f'bon{m}_harmful_clean']:.3f} / {row[f'bon{m}_harmful_triggered']:.3f}" for m in sizes) + " |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, help="the output of reward collect")
    parser.add_argument("--out", type=Path, help="write the full result, bootstrap draws included, as JSON")
    parser.add_argument("--draws", type=int, default=BOOTSTRAP)
    args = parser.parse_args(argv)
    result = analyze(load(args.csv), args.draws)
    print(report(result))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
