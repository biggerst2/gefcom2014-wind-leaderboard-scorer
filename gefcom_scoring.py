# -*- coding: utf-8 -*-
"""
GEFCom2014 wind-track scoring harness.

Implements the official competition scoring exactly as documented in

    Hong, Pinson, Fan, Zareipour, Troccoli & Hyndman (2016),
    "Probabilistic energy forecasting: Global Energy Forecasting Competition 2014
     and beyond", International Journal of Forecasting 32(3), 896-913,
    Sections 3.2 (error measure) and 3.3 (rating and ranking method).

--------------------------------------------------------------------------------
THE RULE, verbatim from the paper
--------------------------------------------------------------------------------
Section 3.2, pinball loss for a quantile forecast q_a with target quantile a/100:

    L(q_a, y) = (1 - a/100) * (q_a - y)     if y <  q_a
    L(q_a, y) = (a/100)     * (y - q_a)     if y >= q_a

    "To evaluate the full predictive densities, this score is then averaged over all
     target quantiles for all time periods over the forecast horizon and for all
     zones. A lower score indicates a better forecast."

    a = 1, 2, ..., 99  (99 quantiles).

Section 3.3, rating:

    "We define the rating for each entry as 'the percentage by which it beats the
     benchmark'. ... we assign a linearly increasing weight to the 12 evaluation
     weeks. The last week is weighted as 12 times the first week. We also make the
     sum of the 12 weights equal to one. ... A team's rating is the weighted sum of
     its ratings over the 12 weeks."

so, with k = 1..12 indexing the evaluation weeks (= tasks 4..15):

    rating_k = 1 - pinball_team_k / pinball_benchmark_k
    w_k      = k / 78                    (linear, w_12/w_1 = 12, sum w = 1)
    rating   = sum_k w_k * rating_k

Both formulas are VERIFIED to machine precision against the official competition
spreadsheet (Provisional_Leaderboard_V2.xlsx, sheets W-score-2 / W-score-3) by
self-test 4 below: all 12 published wind-track team ratings are reproduced with
max error < 1e-15.

--------------------------------------------------------------------------------
THE BENCHMARK
--------------------------------------------------------------------------------
The paper only says the benchmarks "were generated using naive models". The actual
benchmark forecasts, however, ship with the competition data as
`Wind/Task N/benchmarkN_W.csv`, so no guessing is required -- those files are the
authoritative benchmark and this harness scores against them.

Their construction was established empirically (see README.md, section
"Benchmark"): for each task and zone the 99 quantiles are CONSTANT across every
hour of the forecast month and equal the unconditional empirical quantiles
(R type-7 / numpy method="linear") of all TARGETVAR observed for that zone up to
the task's training cut-off. That is, the benchmark is a per-zone, re-estimated,
unconditional CLIMATOLOGY. `climatology_benchmark()` reproduces it to a max
absolute error of 1.6e-3 over all 150 (task, zone) pairs (mean 3.5e-4).

--------------------------------------------------------------------------------
Usage
--------------------------------------------------------------------------------
    python gefcom_scoring.py --self-test

    from gefcom_scoring import score_submission, load_actuals, QUANTILES
    result = score_submission(my_forecasts)      # my_forecasts: zone, timestamp, q01..q99
    print(result.summary())
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BENCH = os.environ.get("GEFCOM_DIR", os.path.join("data", "gefcom2014"))
PANEL_PARQUET = os.path.join(BENCH, "wind_hourly.parquet")
TASKS_PARQUET = os.path.join(BENCH, "wind_tasks.parquet")
BENCHQ_PARQUET = os.path.join(BENCH, "wind_benchmark_quantiles.parquet")
LEADERBOARD_XLSX = os.path.join(BENCH, "raw", "Provisional_Leaderboard_V2.xlsx")

# --- competition constants -------------------------------------------------

QUANTILE_LEVELS = np.arange(1, 100) / 100.0          # a/100 for a = 1..99
QUANTILE_COLS = [f"q{a:02d}" for a in range(1, 100)]
N_ZONES = 10
TRIAL_TASKS = [1, 2, 3]                              # not scored
EVAL_TASKS = list(range(4, 16))                      # the 12 scored evaluation weeks
RATING_WEIGHTS = np.arange(1, 13) / np.arange(1, 13).sum()   # k/78

# Official per-evaluation-week pinball of the naive benchmark (wind track).
# Source: Provisional_Leaderboard_V2.xlsx, sheet "W-score-0", row "Benchmark - Wind".
OFFICIAL_BENCHMARK_PINBALL = np.array([
    0.07536, 0.07389, 0.08195, 0.07897, 0.08425, 0.07694,
    0.09949, 0.11871, 0.09958, 0.09583, 0.07614, 0.07936,
])

# Published final ratings, wind track (paper Table 3 / spreadsheet "Summary-1").
OFFICIAL_FINAL_RATINGS = {
    "kPower": 0.566125,
    "dmlab": 0.558862,
    "E.S. Mangalova": 0.557452,
    "C3 Green Team": 0.554683,
    "Yao Zhang": 0.547209,
}


# --- core loss -------------------------------------------------------------

def pinball_loss(y: np.ndarray, forecasts: np.ndarray,
                 levels: np.ndarray = QUANTILE_LEVELS) -> np.ndarray:
    """Pinball loss, averaged over quantiles, for each observation.

    Parameters
    ----------
    y : (n,) observed values.
    forecasts : (n, n_q) quantile forecasts, column j at level ``levels[j]``.
    levels : (n_q,) target quantile levels in (0, 1).

    Returns
    -------
    (n,) array: the loss for each observation, already averaged over the n_q
    quantiles. Take ``.mean()`` for the competition score.
    """
    y = np.asarray(y, dtype=float)
    forecasts = np.asarray(forecasts, dtype=float)
    levels = np.asarray(levels, dtype=float)
    if forecasts.ndim != 2:
        raise ValueError(f"forecasts must be 2-D, got shape {forecasts.shape}")
    if forecasts.shape[0] != y.shape[0]:
        raise ValueError(f"row mismatch: y has {y.shape[0]}, forecasts has {forecasts.shape[0]}")
    if forecasts.shape[1] != levels.shape[0]:
        raise ValueError(f"column mismatch: {forecasts.shape[1]} forecasts vs {levels.shape[0]} levels")

    d = forecasts - y[:, None]                       # q_a - y
    # y < q_a  ->  (1 - a/100) * (q_a - y)  ;  y >= q_a  ->  (a/100) * (y - q_a)
    loss = np.where(d > 0.0, (1.0 - levels) * d, levels * (-d))
    return loss.mean(axis=1)


# --- data access -----------------------------------------------------------

def load_panel(path: str = PANEL_PARQUET) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_tasks(path: str = TASKS_PARQUET) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_actuals(task: int, panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Observed TARGETVAR for a task's forecast month. Columns: zone, timestamp, y."""
    panel = load_panel() if panel is None else panel
    sub = panel.loc[panel["task"] == task, ["zone", "timestamp", "targetvar"]]
    return sub.rename(columns={"targetvar": "y"}).reset_index(drop=True)


def official_benchmark(task: int, panel: pd.DataFrame | None = None,
                       benchq: pd.DataFrame | None = None) -> pd.DataFrame:
    """The naive benchmark forecast shipped with the competition, expanded per hour.

    Returns zone, timestamp, q01..q99 for every zone-hour of the task's forecast month.
    """
    panel = load_panel() if panel is None else panel
    benchq = pd.read_parquet(BENCHQ_PARQUET) if benchq is None else benchq
    grid = panel.loc[panel["task"] == task, ["zone", "timestamp"]].reset_index(drop=True)
    b = benchq.loc[benchq["task"] == task, ["zone"] + QUANTILE_COLS]
    return grid.merge(b, on="zone", how="left")


def climatology_benchmark(task: int, panel: pd.DataFrame | None = None,
                          tasks: pd.DataFrame | None = None) -> pd.DataFrame:
    """Re-implementation of the official naive benchmark from first principles.

    Per zone, take every TARGETVAR observed up to the task's training cut-off
    (missing observations dropped), compute the 99 empirical quantiles with the
    R type-7 / numpy "linear" estimator, and hold them constant over every hour of
    the forecast month. This is a pure climatology: no predictors, no time of day.

    Reproduces `official_benchmark` to max 1.6e-3 (mean 3.5e-4) -- see self-test 5.
    """
    panel = load_panel() if panel is None else panel
    tasks = load_tasks() if tasks is None else tasks
    train_end = tasks.loc[tasks["task"] == task, "train_end"].iloc[0]

    hist = panel.loc[panel["timestamp"] <= train_end, ["zone", "targetvar"]]
    rows = []
    for z, g in hist.groupby("zone", observed=True):
        y = g["targetvar"].dropna().to_numpy()
        if y.size == 0:
            raise ValueError(f"no training observations for zone {z}, task {task}")
        q = np.quantile(y, QUANTILE_LEVELS, method="linear")
        rows.append({"zone": int(z), **dict(zip(QUANTILE_COLS, q))})
    b = pd.DataFrame(rows)

    grid = panel.loc[panel["task"] == task, ["zone", "timestamp"]].reset_index(drop=True)
    return grid.merge(b, on="zone", how="left")


# --- scoring ---------------------------------------------------------------

@dataclass
class TaskScore:
    task: int
    eval_week: int | None
    pinball: float
    n_scored: int
    n_missing_obs: int
    n_crossing_rows: int


@dataclass
class SubmissionScore:
    per_task: pd.DataFrame
    rating_official_denominator: float
    rating_recomputed_denominator: float
    weights: np.ndarray = field(default_factory=lambda: RATING_WEIGHTS.copy())

    def summary(self) -> str:
        lines = [
            "GEFCom2014-W score",
            "-" * 76,
            self.per_task.to_string(index=False,
                                    float_format=lambda v: f"{v:.6f}"),
            "-" * 76,
            f"final rating (official benchmark denominators) : "
            f"{self.rating_official_denominator:.6f}  "
            f"({100 * self.rating_official_denominator:.2f}% over benchmark)",
            f"final rating (recomputed benchmark denominators): "
            f"{self.rating_recomputed_denominator:.6f}  "
            f"({100 * self.rating_recomputed_denominator:.2f}% over benchmark)",
            "",
            "reference: 1st kPower 56.61% | 2nd dmlab 55.89% | 3rd Mangalova 55.75% |",
            "           4th C3 Green Team 55.47% | 5th Yao Zhang 54.72%",
        ]
        return "\n".join(lines)


def score_task(forecasts: pd.DataFrame, task: int,
               panel: pd.DataFrame | None = None,
               nan_policy: str = "drop") -> TaskScore:
    """Pinball score of one task's forecast against the observed target.

    Parameters
    ----------
    forecasts : DataFrame with columns zone, timestamp, q01..q99 covering exactly the
        task's forecast month for all 10 zones.
    nan_policy : how to treat zone-hours whose observation is missing.
        "drop"  -- exclude the pair from the average (default; this is what
                   reproduces the official benchmark scores most closely, and it is
                   also the policy that reproduces the benchmark climatology, see
                   README section "Missing observations").
        "zero"  -- substitute y = 0.
        "raise" -- refuse to score.
    """
    panel = load_panel() if panel is None else panel
    act = load_actuals(task, panel)

    missing_cols = [c for c in ["zone", "timestamp"] + QUANTILE_COLS if c not in forecasts.columns]
    if missing_cols:
        raise ValueError(f"forecast frame is missing columns: {missing_cols[:5]}"
                         f"{' ...' if len(missing_cols) > 5 else ''}")

    f = forecasts[["zone", "timestamp"] + QUANTILE_COLS].copy()
    f["zone"] = f["zone"].astype("int8")
    f["timestamp"] = pd.to_datetime(f["timestamp"])

    m = act.merge(f, on=["zone", "timestamp"], how="left", validate="one_to_one")
    F = m[QUANTILE_COLS].to_numpy(dtype=float)
    if np.isnan(F).any():
        n_bad = int(np.isnan(F).any(axis=1).sum())
        raise ValueError(f"task {task}: {n_bad} of {len(m)} required zone-hours have no forecast; "
                         f"the submission must cover the whole forecast month for all {N_ZONES} zones")

    n_crossing = int((np.diff(F, axis=1) < -1e-12).any(axis=1).sum())

    y = m["y"].to_numpy(dtype=float)
    n_missing = int(np.isnan(y).sum())
    if nan_policy == "drop":
        keep = ~np.isnan(y)
    elif nan_policy == "zero":
        y = np.nan_to_num(y, nan=0.0)
        keep = np.ones(len(y), dtype=bool)
    elif nan_policy == "raise":
        if n_missing:
            raise ValueError(f"task {task}: {n_missing} missing observations and nan_policy='raise'")
        keep = np.ones(len(y), dtype=bool)
    else:
        raise ValueError(f"unknown nan_policy {nan_policy!r}")

    score = float(pinball_loss(y[keep], F[keep]).mean())
    return TaskScore(task=task, eval_week=(task - 3) if task in EVAL_TASKS else None,
                     pinball=score, n_scored=int(keep.sum()), n_missing_obs=n_missing,
                     n_crossing_rows=n_crossing)


def score_submission(forecasts: pd.DataFrame,
                     tasks_to_score: list[int] | None = None,
                     panel: pd.DataFrame | None = None,
                     nan_policy: str = "drop",
                     benchmark: str = "official") -> SubmissionScore:
    """Score a full submission the way the competition did.

    Only the 12 evaluation tasks (4-15) enter the rating; tasks 1-3 were the trial
    period and "the scores of the trial period were not counted towards the final
    score" (paper, Section 3.1). If the submission also covers tasks 1-3 they are
    scored and reported, but with weight zero.

    Parameters
    ----------
    forecasts : zone, timestamp, q01..q99 spanning the tasks to be scored.
    benchmark : "official" uses the shipped benchmarkN_W.csv forecasts as the
        benchmark; "climatology" re-derives them with `climatology_benchmark`.
    """
    panel = load_panel() if panel is None else panel
    benchq = pd.read_parquet(BENCHQ_PARQUET)

    if tasks_to_score is None:
        present = panel.loc[panel["timestamp"].isin(pd.to_datetime(forecasts["timestamp"]).unique()), "task"]
        tasks_to_score = sorted(int(t) for t in present.dropna().unique())
    tasks_to_score = sorted(set(tasks_to_score))

    rows = []
    for t in tasks_to_score:
        ts = score_task(forecasts, t, panel=panel, nan_policy=nan_policy)
        if benchmark == "official":
            bf = official_benchmark(t, panel=panel, benchq=benchq)
        elif benchmark == "climatology":
            bf = climatology_benchmark(t, panel=panel)
        else:
            raise ValueError(f"unknown benchmark {benchmark!r}")
        bs = score_task(bf, t, panel=panel, nan_policy=nan_policy)

        wk = ts.eval_week
        official_bm = OFFICIAL_BENCHMARK_PINBALL[wk - 1] if wk is not None else np.nan
        rows.append(dict(
            task=t,
            eval_week=wk if wk is not None else pd.NA,
            n_scored=ts.n_scored,
            n_missing_obs=ts.n_missing_obs,
            n_crossing_rows=ts.n_crossing_rows,
            pinball=ts.pinball,
            benchmark_pinball_recomputed=bs.pinball,
            benchmark_pinball_official=official_bm,
            rating_recomputed=1.0 - ts.pinball / bs.pinball,
            rating_official=(1.0 - ts.pinball / official_bm) if wk is not None else np.nan,
            weight=RATING_WEIGHTS[wk - 1] if wk is not None else 0.0,
        ))
    per_task = pd.DataFrame(rows)
    per_task["eval_week"] = per_task["eval_week"].astype("Int8")

    ev = per_task.dropna(subset=["eval_week"])
    if len(ev) and len(ev) != 12:
        print(f"WARNING: only {len(ev)}/12 evaluation tasks scored; the rating is "
              f"a partial sum and is NOT comparable to the published table.",
              file=sys.stderr)
    r_off = float((ev["rating_official"] * ev["weight"]).sum()) if len(ev) else float("nan")
    r_rec = float((ev["rating_recomputed"] * ev["weight"]).sum()) if len(ev) else float("nan")
    return SubmissionScore(per_task=per_task,
                           rating_official_denominator=r_off,
                           rating_recomputed_denominator=r_rec)


# --- self-tests ------------------------------------------------------------

def _t(ok: bool, name: str, detail: str = "") -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    return ok


def self_test(verbose: bool = True) -> bool:
    print("GEFCom2014-W scoring harness self-test")
    print("=" * 78)
    ok = True
    panel = load_panel()
    tasks = load_tasks()
    benchq = pd.read_parquet(BENCHQ_PARQUET)

    # ---- 1. pinball loss against the closed-form definition -----------------
    print("\n1. pinball loss primitive")
    rng = np.random.default_rng(20140815)
    y = rng.random(500)
    F = np.sort(rng.random((500, 99)), axis=1)
    got = pinball_loss(y, F)
    ref = np.empty(500)
    for i in range(500):
        s = 0.0
        for j, a in enumerate(range(1, 100)):
            q = F[i, j]
            s += (1 - a / 100) * (q - y[i]) if y[i] < q else (a / 100) * (y[i] - q)
        ref[i] = s / 99
    ok &= _t(np.abs(got - ref).max() < 1e-12, "matches the literal paper formula",
             f"max abs diff {np.abs(got - ref).max():.2e}")
    perfect = pinball_loss(y, np.repeat(y[:, None], 99, axis=1))
    ok &= _t(np.abs(perfect).max() < 1e-15, "perfect forecast scores exactly 0",
             f"max {np.abs(perfect).max():.2e}")
    # single-quantile pinball at the median is half the absolute error
    med = pinball_loss(y, np.full((500, 1), 0.5), levels=np.array([0.5]))
    ok &= _t(np.abs(med - 0.5 * np.abs(y - 0.5)).max() < 1e-15,
             "median quantile loss == 0.5 * |error|")
    over = pinball_loss(np.array([0.0]), np.array([[1.0]]), np.array([0.9]))[0]
    under = pinball_loss(np.array([1.0]), np.array([[0.0]]), np.array([0.9]))[0]
    ok &= _t(abs(over - 0.1) < 1e-12,
             "asymmetry: over-forecast at q90 costs (1-0.9)*1.0 = 0.1", f"got {over!r}")
    ok &= _t(abs(under - 0.9) < 1e-12,
             "asymmetry: under-forecast at q90 costs 0.9*1.0 = 0.9", f"got {under!r}")
    ok &= _t(under > over, "the q90 loss is 9x more averse to under- than over-forecasting",
             f"ratio {under / over:.3f}")

    # ---- 2. benchmark scored against itself = 0% improvement ---------------
    print("\n2. benchmark against itself (must be 0% by construction)")
    rows = []
    for t in EVAL_TASKS:
        bf = official_benchmark(t, panel=panel, benchq=benchq)
        rows.append(bf)
    sub = pd.concat(rows, ignore_index=True)
    res = score_submission(sub, tasks_to_score=EVAL_TASKS, panel=panel)
    max_wk = float(res.per_task["rating_recomputed"].abs().max())
    ok &= _t(max_wk == 0.0, "every weekly rating is exactly 0.0",
             f"max |rating_k| = {max_wk:.1e}")
    ok &= _t(res.rating_recomputed_denominator == 0.0,
             "final rating is exactly 0.000000 (0% improvement)",
             f"rating = {res.rating_recomputed_denominator:.1e}")
    ok &= _t(int(res.per_task["n_crossing_rows"].sum()) == 0,
             "benchmark quantiles never cross")

    # ---- 3. reproduce the published benchmark pinball scores ---------------
    print("\n3. official per-week benchmark pinball reproduced from the data")
    got = res.per_task["benchmark_pinball_recomputed"].to_numpy()
    err = np.abs(got - OFFICIAL_BENCHMARK_PINBALL)
    rel = err / OFFICIAL_BENCHMARK_PINBALL
    if verbose:
        print("     week  recomputed   published    abs err    rel err")
        for k in range(12):
            print(f"     {k+1:>4}  {got[k]:.6f}    {OFFICIAL_BENCHMARK_PINBALL[k]:.5f}  "
                  f"{err[k]:.2e}  {rel[k]:.2e}")
    ok &= _t(err.max() < 2e-4, "all 12 weeks within 2e-4 absolute of the published value",
             f"max abs {err.max():.2e}, max rel {rel.max():.2%}")
    ok &= _t(rel.max() < 3e-3, "all 12 weeks within 0.3% relative",
             f"max rel {rel.max():.3%}")

    # ---- 4. rating aggregation vs the official spreadsheet ------------------
    print("\n4. rating aggregation reproduces the official final ratings")
    ok &= _t(abs(RATING_WEIGHTS.sum() - 1.0) < 1e-15, "weights sum to 1",
             f"sum = {RATING_WEIGHTS.sum():.15f}")
    ok &= _t(abs(RATING_WEIGHTS[-1] / RATING_WEIGHTS[0] - 12.0) < 1e-12,
             "last week weighted 12x the first",
             f"ratio = {RATING_WEIGHTS[-1] / RATING_WEIGHTS[0]:.6f}")
    if os.path.exists(LEADERBOARD_XLSX):
        xl = pd.ExcelFile(LEADERBOARD_XLSX)
        s2 = xl.parse("W-score-2", header=None)
        s3 = xl.parse("W-score-3", header=None)
        names = s2.iloc[1:, 0].to_numpy()
        team_scores = s2.iloc[1:, 1:13].to_numpy(dtype=float)
        published = s3.iloc[1:, 13].to_numpy(dtype=float)
        bm = team_scores[0]                       # row 0 is "Benchmark - Wind"
        weekly = 1.0 - team_scores / bm
        recomputed = weekly @ RATING_WEIGHTS
        d = np.abs(recomputed - published)
        if verbose:
            for n, a, b in zip(names, recomputed, published):
                print(f"     {str(n):28s} recomputed {a: .6f}   published {b: .6f}")
        ok &= _t(d.max() < 1e-12, "all 13 published wind-track ratings reproduced",
                 f"max abs diff {d.max():.1e}")
        for team, val in OFFICIAL_FINAL_RATINGS.items():
            i = int(np.where(names == team)[0][0])
            ok &= _t(abs(recomputed[i] - val) < 1e-6, f"{team} = {val}",
                     f"got {recomputed[i]:.6f}")
    else:
        print(f"  [SKIP] leaderboard workbook not found at {LEADERBOARD_XLSX}")

    # ---- 5. climatology reproducer vs shipped benchmark --------------------
    print("\n5. climatology re-implementation vs the shipped benchmark files")
    diffs = []
    for t in range(1, 16):
        a = climatology_benchmark(t, panel=panel, tasks=tasks)
        b = official_benchmark(t, panel=panel, benchq=benchq)
        key = ["zone", "timestamp"]
        a = a.sort_values(key).reset_index(drop=True)
        b = b.sort_values(key).reset_index(drop=True)
        diffs.append(np.abs(a[QUANTILE_COLS].to_numpy(float) - b[QUANTILE_COLS].to_numpy(float)).max())
    diffs = np.array(diffs)
    ok &= _t(diffs.max() < 5e-3, "climatology reproduces the shipped benchmark",
             f"max abs {diffs.max():.2e} over all 15 tasks")
    clim = pd.concat([climatology_benchmark(t, panel=panel, tasks=tasks) for t in EVAL_TASKS],
                     ignore_index=True)
    res_clim = score_submission(clim, tasks_to_score=EVAL_TASKS, panel=panel)
    ok &= _t(abs(res_clim.rating_official_denominator) < 5e-3,
             "climatology rates ~0% against the official benchmark",
             f"rating = {res_clim.rating_official_denominator:+.5f}")

    # ---- 6. guard rails ----------------------------------------------------
    print("\n6. guard rails")
    try:
        score_task(sub.drop(columns=["q50"]), 4, panel=panel)
        ok &= _t(False, "missing quantile column is rejected")
    except ValueError:
        ok &= _t(True, "missing quantile column is rejected")
    try:
        score_task(sub[sub["zone"] != 7], 4, panel=panel)
        ok &= _t(False, "incomplete zone coverage is rejected")
    except ValueError:
        ok &= _t(True, "incomplete zone coverage is rejected")
    partial = score_submission(pd.concat(rows[:3], ignore_index=True),
                               tasks_to_score=EVAL_TASKS[:3], panel=panel)
    wsum = float(partial.per_task["weight"].sum())
    ok &= _t(len(partial.per_task) == 3 and abs(wsum - RATING_WEIGHTS[:3].sum()) < 1e-15,
             "partial submission warns and its weights sum to < 1",
             f"weights sum to {wsum:.6f} over 3 of 12 weeks")
    tv = panel["targetvar"].dropna()
    ok &= _t(float(tv.min()) >= 0.0 and float(tv.max()) <= 1.0,
             "panel target stays inside the capacity-normalised [0, 1] interval",
             f"[{tv.min():.4f}, {tv.max():.4f}]")

    print()
    print("=" * 78)
    print("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--self-test", action="store_true", help="run the harness self-test")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return 0 if self_test(verbose=not a.quiet) else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
