# -*- coding: utf-8 -*-
"""
Build the GEFCom2014 wind-track (GEFCom2014-W) benchmark dataset into tidy parquet.

Acquisition + normalisation only. No modelling here.

Inputs (already downloaded, never modified by this script):
    <BENCH>/GEFCom2014.zip                          raw outer archive, archival source of truth
    <BENCH>/raw/GEFCom2014-W_V2.zip                 wind track only
    <BENCH>/raw/wind_extracted/Wind/...             extracted CSVs
    <BENCH>/raw/Provisional_Leaderboard_V2.xlsx     official per-week scores + ratings

Outputs (all NEW files, written under <BENCH> only; <BENCH> = $GEFCOM_DIR or ./data/gefcom2014):
    <BENCH>/wind_hourly.parquet                 tidy hourly panel, 10 zones x 17,544 h
    <BENCH>/wind_tasks.parquet                  task-window metadata (15 rows)
    <BENCH>/wind_benchmark_quantiles.parquet    official naive benchmark, compact (150 rows)
    <BENCH>/qa_report.json                      sanity-check results
    <BENCH>/MANIFEST.json                       provenance + SHA-256 of every artefact

Idempotent: re-running reproduces byte-comparable parquet content from the same raw input.
Never overwrites anything outside <BENCH>.

Usage:
    python gefcom_build_dataset.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

BENCH = os.environ.get("GEFCOM_DIR", os.path.join("data", "gefcom2014"))
OUTER_ZIP = os.path.join(BENCH, "GEFCom2014.zip")
RAW = os.path.join(BENCH, "raw")
WIND_ZIP = os.path.join(RAW, "GEFCom2014-W_V2.zip")
WIND = os.path.join(RAW, "wind_extracted", "Wind")

# members of the outer archive we take; the L / P / S / E tracks are deliberately left alone
OUTER_MEMBERS = {
    "GEFCom2014 Data/GEFCom2014-W_V2.zip": "GEFCom2014-W_V2.zip",
    "GEFCom2014 Data/READ ME_V2.txt": "READ_ME_V2.txt",
    "GEFCom2014 Data/Provisional_Leaderboard_V2.xlsx": "Provisional_Leaderboard_V2.xlsx",
}

N_TASKS = 15
N_ZONES = 10
EVAL_TASKS = list(range(4, 16))  # tasks 4-15 = the 12 scored evaluation weeks
UV = ["U10", "V10", "U100", "V100"]

# Official per-evaluation-week pinball of the naive benchmark, wind track.
# Source: Provisional_Leaderboard_V2.xlsx, sheet "W-score-0", row "Benchmark - Wind".
OFFICIAL_BENCHMARK_PINBALL = [
    0.07536, 0.07389, 0.08195, 0.07897, 0.08425, 0.07694,
    0.09949, 0.11871, 0.09958, 0.09583, 0.07614, 0.07936,
]


# ------------------------------------------------------------------- extraction

def ensure_extracted(verbose: bool = True) -> None:
    """Recreate raw/ and raw/wind_extracted/ from the archival outer zip if absent.

    Extraction is ~436 MB of CSV; it is an intermediate and may be deleted at any
    time to reclaim the space. Only the WIND track is ever extracted.
    """
    import zipfile

    if not os.path.exists(OUTER_ZIP):
        raise FileNotFoundError(
            f"archival zip missing: {OUTER_ZIP}\n"
            "re-download from https://www.dropbox.com/s/pqenrr2mcvl0hk9/GEFCom2014.zip?dl=1"
        )
    os.makedirs(RAW, exist_ok=True)

    missing = [m for m, out in OUTER_MEMBERS.items() if not os.path.exists(os.path.join(RAW, out))]
    if missing:
        with zipfile.ZipFile(OUTER_ZIP) as z:
            for member in missing:
                out = os.path.join(RAW, OUTER_MEMBERS[member])
                if verbose:
                    print(f"  extracting {member} -> {out}")
                with open(out, "wb") as f:
                    f.write(z.read(member))

    if not os.path.isdir(WIND):
        dest = os.path.join(RAW, "wind_extracted")
        if verbose:
            print(f"  extracting wind track -> {dest}")
        with zipfile.ZipFile(WIND_ZIP) as z:
            z.extractall(dest)

    # the per-task inner zips
    for t in range(1, N_TASKS + 1):
        for stem in (f"Task{t}_W_Zone1_10", f"TaskExpVars{t}_W_Zone1_10"):
            inner = os.path.join(WIND, f"Task {t}", f"{stem}.zip")
            if not os.path.isdir(os.path.join(WIND, f"Task {t}", stem)):
                if not os.path.exists(inner):
                    raise FileNotFoundError(inner)
                if verbose:
                    print(f"  extracting {stem}")
                with zipfile.ZipFile(inner) as z:
                    z.extractall(os.path.join(WIND, f"Task {t}"))


# --------------------------------------------------------------------------- io

def _read_concat(pattern: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["ts"] = pd.to_datetime(d["TIMESTAMP"], format="%Y%m%d %H:%M")
    return d


def load_train(task: int) -> pd.DataFrame:
    """Cumulative training file for a task: TARGETVAR + u/v from 2012-01-01 01:00 on."""
    return _read_concat(os.path.join(WIND, f"Task {task}", f"Task{task}_W_Zone1_10", f"Task{task}_W_Zone*.csv"))


def load_expvars(task: int) -> pd.DataFrame:
    """Explanatory variables (ECMWF u/v) for the task's forecast month only."""
    return _read_concat(
        os.path.join(WIND, f"Task {task}", f"TaskExpVars{task}_W_Zone1_10", f"TaskExpVars{task}_W_Zone*.csv")
    )


def load_benchmark(task: int) -> pd.DataFrame:
    """Official naive benchmark forecast: 99 quantiles per zone-hour of the forecast month."""
    d = pd.read_csv(os.path.join(WIND, f"Task {task}", f"benchmark{task}_W.csv"))
    d["ts"] = pd.to_datetime(d["TIMESTAMP"], format="%Y%m%d %H:%M")
    return d


def load_solution15() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(WIND, "Solution to Task 15", "solution15_W.csv"))
    d["ts"] = pd.to_datetime(d["TIMESTAMP"], format="%Y%m%d %H:%M")
    return d


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------- derivation

def wind_speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.hypot(u, v)


def wind_direction(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Meteorological direction in degrees: the direction the wind blows FROM.

    0/360 = northerly (from the north), 90 = easterly, 180 = southerly, 270 = westerly.
    u is the zonal (west->east positive) and v the meridional (south->north positive)
    component, so a wind blowing towards the east (u>0, v=0) comes FROM the west = 270 deg.
    """
    return np.mod(180.0 + np.degrees(np.arctan2(u, v)), 360.0)


# ------------------------------------------------------------------------ build

def build_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    qa: dict = {}

    # --- task windows, read straight off the benchmark files (authoritative) ---
    windows = {}
    for t in range(1, N_TASKS + 1):
        b = load_benchmark(t)
        windows[t] = (b["ts"].min(), b["ts"].max())

    # --- the panel: last training file carries every historical row, append-only ---
    full = load_train(N_TASKS)[["ZONEID", "ts", "TARGETVAR"] + UV].copy()

    # task 15's forecast month (Dec 2013) is not in any training file
    ev15 = load_expvars(N_TASKS)[["ZONEID", "ts"] + UV].copy()
    sol15 = load_solution15()[["ZONEID", "ts", "TARGETVAR"]]
    tail = ev15.merge(sol15, on=["ZONEID", "ts"], how="left")
    panel = pd.concat([full, tail[["ZONEID", "ts", "TARGETVAR"] + UV]], ignore_index=True)

    # --- verification: the ExpVars handed out for month M are bit-identical to the
    #     u/v that later shows up in the training file. Checked for tasks 1-14. ---
    ev_max_diff = 0.0
    for t in range(1, N_TASKS):
        ev = load_expvars(t).set_index(["ZONEID", "ts"])[UV].sort_index()
        tr = load_train(t + 1).set_index(["ZONEID", "ts"])[UV].sort_index()
        tr = tr.loc[tr.index.intersection(ev.index)]
        if len(tr) != len(ev):
            raise AssertionError(f"ExpVars/train index mismatch, task {t}")
        ev_max_diff = max(ev_max_diff, float((ev - tr).abs().to_numpy().max()))
    qa["expvars_vs_train_max_abs_diff"] = ev_max_diff
    if ev_max_diff != 0.0:
        raise AssertionError(f"ExpVars differ from later training u/v (max {ev_max_diff})")

    # --- verification: training files are append-only (no silent revisions) ---
    rev_max_diff = 0.0
    prev = load_train(1).set_index(["ZONEID", "ts"]).sort_index()
    for t in range(2, N_TASKS + 1):
        cur = load_train(t).set_index(["ZONEID", "ts"]).sort_index()
        idx = cur.index.intersection(prev.index)
        cols = ["TARGETVAR"] + UV
        d = (cur.loc[idx, cols] - prev.loc[idx, cols]).abs().to_numpy()
        rev_max_diff = max(rev_max_diff, float(np.nanmax(d)))
        if bool((cur.loc[idx, "TARGETVAR"].isna() != prev.loc[idx, "TARGETVAR"].isna()).any()):
            raise AssertionError(f"NaN pattern changed between tasks {t-1} and {t}")
        prev = cur
    qa["train_append_only_max_abs_diff"] = rev_max_diff
    if rev_max_diff != 0.0:
        raise AssertionError("training files are not append-only")

    # --- tidy up ---
    panel = panel.rename(
        columns={"ZONEID": "zone", "ts": "timestamp", "TARGETVAR": "targetvar",
                 "U10": "u10", "V10": "v10", "U100": "u100", "V100": "v100"}
    )
    panel = panel.sort_values(["zone", "timestamp"], kind="mergesort").reset_index(drop=True)

    panel["ws10"] = wind_speed(panel.u10.to_numpy(), panel.v10.to_numpy())
    panel["ws100"] = wind_speed(panel.u100.to_numpy(), panel.v100.to_numpy())
    panel["wd10"] = wind_direction(panel.u10.to_numpy(), panel.v10.to_numpy())
    panel["wd100"] = wind_direction(panel.u100.to_numpy(), panel.v100.to_numpy())

    # lead-time structure: timestamps are hour-ENDING; the 00Z run of a given day
    # covers 01:00..00:00(+1d) at lead 1..24 h.
    issue = (panel.timestamp - pd.Timedelta(hours=1)).dt.floor("D")
    panel["issue_time"] = issue
    panel["lead_h"] = ((panel.timestamp - issue) / pd.Timedelta(hours=1)).astype("int16")

    # task membership
    panel["task"] = pd.NA
    for t, (lo, hi) in windows.items():
        m = (panel.timestamp >= lo) & (panel.timestamp <= hi)
        panel.loc[m, "task"] = t
    panel["task"] = panel["task"].astype("Int8")
    panel["split"] = np.where(panel.task.isna(), "history", "task_forecast")
    panel["is_eval"] = panel.task.isin(EVAL_TASKS).fillna(False)
    panel["eval_week"] = (panel.task - 3).where(panel.task.isin(EVAL_TASKS)).astype("Int8")

    panel["zone"] = panel["zone"].astype("int8")
    panel["split"] = panel["split"].astype("category")

    panel = panel[
        ["zone", "timestamp", "targetvar", "u10", "v10", "u100", "v100",
         "ws10", "ws100", "wd10", "wd100",
         "issue_time", "lead_h", "task", "eval_week", "is_eval", "split"]
    ]

    # --- task metadata table ---
    rows = []
    weights = np.arange(1, 13) / np.arange(1, 13).sum()  # w_k = k/78, sum = 1, last = 12x first
    for t in range(1, N_TASKS + 1):
        lo, hi = windows[t]
        tr = load_train(t)
        ev_week = t - 3 if t in EVAL_TASKS else pd.NA
        rows.append(
            dict(
                task=t,
                is_evaluation=t in EVAL_TASKS,
                eval_week=ev_week,
                forecast_month=f"{lo.year:04d}-{lo.month:02d}",
                train_start=tr["ts"].min(),
                train_end=tr["ts"].max(),
                n_train_hours_per_zone=int(len(tr) // N_ZONES),
                forecast_start=lo,
                forecast_end=hi,
                n_forecast_hours_per_zone=int((hi - lo) / pd.Timedelta(hours=1)) + 1,
                n_forecast_days=int(((hi - lo) / pd.Timedelta(hours=1)) + 1) // 24,
                n_forecast_rows=int(N_ZONES * (((hi - lo) / pd.Timedelta(hours=1)) + 1)),
                official_benchmark_pinball=(
                    OFFICIAL_BENCHMARK_PINBALL[t - 4] if t in EVAL_TASKS else np.nan
                ),
                rating_weight=(weights[t - 4] if t in EVAL_TASKS else np.nan),
            )
        )
    tasks = pd.DataFrame(rows)
    tasks["eval_week"] = tasks["eval_week"].astype("Int8")

    # --- official benchmark forecasts, compact form ---
    # Verified below: within a (task, zone) the 99 quantiles are constant across all
    # hours of the forecast month, i.e. the benchmark is an unconditional climatology.
    bench_rows = []
    max_within_spread = 0.0
    for t in range(1, N_TASKS + 1):
        b = load_benchmark(t)
        qcols = [c for c in b.columns if c not in ("ZONEID", "TIMESTAMP", "ts")]
        for z in range(1, N_ZONES + 1):
            sub = b.loc[b.ZONEID == z, qcols].to_numpy(dtype=float)
            spread = float(np.abs(sub - sub[0]).max())
            max_within_spread = max(max_within_spread, spread)
            rec = {"task": t, "zone": z}
            rec.update({f"q{int(round(float(c) * 100)):02d}": sub[0, i] for i, c in enumerate(qcols)})
            bench_rows.append(rec)
    qa["benchmark_within_month_max_spread"] = max_within_spread
    if max_within_spread != 0.0:
        raise AssertionError("benchmark is not constant within (task, zone) - compact form invalid")
    bench = pd.DataFrame(bench_rows)
    bench["task"] = bench["task"].astype("int8")
    bench["zone"] = bench["zone"].astype("int8")

    return panel, tasks, bench, qa


# ------------------------------------------------------------------ sanity pass

def sanity_checks(panel: pd.DataFrame, tasks: pd.DataFrame, bench: pd.DataFrame, qa: dict) -> dict:
    qa = dict(qa)

    # 1. shape and completeness
    qa["n_rows"] = int(len(panel))
    qa["n_zones"] = int(panel.zone.nunique())
    qa["timestamp_min"] = str(panel.timestamp.min())
    qa["timestamp_max"] = str(panel.timestamp.max())
    per_zone = panel.groupby("zone").size()
    qa["rows_per_zone"] = {int(k): int(v) for k, v in per_zone.items()}
    qa["rows_per_zone_all_equal"] = bool(per_zone.nunique() == 1)

    expected_h = int((panel.timestamp.max() - panel.timestamp.min()) / pd.Timedelta(hours=1)) + 1
    qa["expected_hours_per_zone"] = expected_h
    gaps = {}
    dups = {}
    for z, g in panel.groupby("zone"):
        ts = g.timestamp.to_numpy()
        d = np.diff(ts).astype("timedelta64[h]").astype(int)
        gaps[int(z)] = int((d != 1).sum())
        dups[int(z)] = int(len(ts) - len(np.unique(ts)))
    qa["hourly_gaps_per_zone"] = gaps
    qa["duplicate_timestamps_per_zone"] = dups
    qa["grid_is_complete_hourly"] = bool(all(v == 0 for v in gaps.values())
                                         and all(v == 0 for v in dups.values())
                                         and per_zone.nunique() == 1
                                         and int(per_zone.iloc[0]) == expected_h)

    # 2. target range
    tv = panel.targetvar
    qa["targetvar_min"] = float(tv.min())
    qa["targetvar_max"] = float(tv.max())
    qa["targetvar_out_of_unit_interval"] = int(((tv < 0) | (tv > 1)).sum())
    qa["targetvar_exact_zero"] = int((tv == 0).sum())
    qa["targetvar_exact_one"] = int((tv == 1).sum())

    # 3. NaN map
    nanmap = {c: int(panel[c].isna().sum()) for c in panel.columns if panel[c].dtype.kind in "fiu" or c == "targetvar"}
    qa["nan_counts"] = {k: v for k, v in nanmap.items() if v > 0} or {}
    qa["targetvar_nan_total"] = int(tv.isna().sum())
    qa["targetvar_nan_by_zone"] = {
        int(k): int(v) for k, v in panel.groupby("zone").targetvar.apply(lambda s: s.isna().sum()).items() if v > 0
    }
    nz = panel[panel.targetvar.isna()]
    qa["targetvar_nan_by_month"] = (
        nz.groupby(nz.timestamp.dt.to_period("M").astype(str)).size().to_dict() if len(nz) else {}
    )
    qa["predictor_nan_total"] = int(panel[["u10", "v10", "u100", "v100"]].isna().to_numpy().sum())

    # 4. lead-time structure, measured from the data
    qa["lead_h_values"] = sorted(int(x) for x in panel.lead_h.unique())
    cnt = panel.groupby("lead_h").size()
    qa["lead_h_balanced"] = bool(cnt.nunique() == 1)
    qa["rows_per_lead_h"] = int(cnt.iloc[0])
    step = []
    for z, g in panel.groupby("zone"):
        g = g.sort_values("timestamp")
        step.append(pd.DataFrame({"h": g.timestamp.dt.hour.to_numpy()[1:],
                                  "d": np.abs(np.diff(g.ws100.to_numpy()))}))
    step = pd.concat(step)
    prof = step.groupby("h").d.mean()
    qa["ws100_mean_abs_step_by_hour"] = {int(k): float(v) for k, v in prof.items()}
    qa["ws100_step_at_run_boundary_01h"] = float(prof.loc[1])
    qa["ws100_step_elsewhere_mean"] = float(prof.drop(index=1).mean())
    qa["ws100_run_boundary_ratio"] = float(prof.loc[1] / prof.drop(index=1).mean())

    # 5. timezone anchor from the diurnal shear cycle (physics: shear minimum in the
    #    well-mixed local afternoon, maximum in the stable local night)
    shear = panel.ws100 / panel.ws10.replace(0, np.nan)
    sp = shear.groupby(panel.timestamp.dt.hour).median()
    qa["shear_median_by_hour"] = {int(k): float(v) for k, v in sp.items()}
    qa["shear_min_hour"] = int(sp.idxmin())
    qa["shear_max_hour"] = int(sp.idxmax())

    # 6. seasonality (southern hemisphere expected)
    t = panel.dropna(subset=["targetvar"])
    mm = t.groupby(t.timestamp.dt.month).targetvar.mean()
    qa["monthly_mean_capacity_factor"] = {int(k): float(v) for k, v in mm.items()}
    qa["djf_mean_cf"] = float(mm.loc[[12, 1, 2]].mean())
    qa["jja_mean_cf"] = float(mm.loc[[6, 7, 8]].mean())
    qa["southern_hemisphere_seasonality"] = bool(qa["jja_mean_cf"] > qa["djf_mean_cf"])
    qa["monthly_mean_cf_by_zone"] = {
        int(z): {int(m): float(v) for m, v in g.groupby(g.timestamp.dt.month).targetvar.mean().items()}
        for z, g in t.groupby("zone")
    }

    # 7. forecast-vs-target alignment: NWP skill must peak at lag 0
    xc = {}
    for lag in range(-3, 4):
        acc = []
        for z, g in panel.groupby("zone"):
            g = g.sort_values("timestamp")
            acc.append(pd.DataFrame({"y": g.targetvar.to_numpy(), "x": np.roll(g.ws100.to_numpy(), lag)}))
        a = pd.concat(acc).dropna()
        xc[lag] = float(np.corrcoef(a.x, a.y)[0, 1])
    qa["corr_ws100_vs_targetvar_by_lag_h"] = xc
    qa["alignment_peak_lag_h"] = int(max(xc, key=xc.get))

    # 8. benchmark reproducibility as climatology of the training target
    rep = []
    qs = np.arange(1, 100) / 100.0
    qcols = [f"q{i:02d}" for i in range(1, 100)]
    for t_ in range(1, N_TASKS + 1):
        row = tasks.loc[tasks.task == t_].iloc[0]
        hist = panel[(panel.timestamp <= row.train_end)]
        for z in range(1, N_ZONES + 1):
            y = hist.loc[hist.zone == z, "targetvar"].dropna().to_numpy()
            emp = np.quantile(y, qs, method="linear")  # R type-7
            got = bench.loc[(bench.task == t_) & (bench.zone == z), qcols].to_numpy(float)[0]
            rep.append(float(np.abs(emp - got).max()))
    qa["benchmark_vs_climatology_max_abs_diff"] = float(np.max(rep))
    qa["benchmark_vs_climatology_mean_abs_diff"] = float(np.mean(rep))

    qa["task_windows"] = [
        dict(task=int(r.task), month=r.forecast_month,
             forecast_start=str(r.forecast_start), forecast_end=str(r.forecast_end),
             hours=int(r.n_forecast_hours_per_zone), days=int(r.n_forecast_days),
             is_evaluation=bool(r.is_evaluation))
        for r in tasks.itertuples()
    ]
    return qa


# ------------------------------------------------------------------------- main

def main() -> int:
    print("checking extraction ...")
    ensure_extracted()

    print("building panel ...")
    panel, tasks, bench, qa = build_panel()
    print(f"  panel {panel.shape}, tasks {tasks.shape}, benchmark {bench.shape}")

    print("running sanity checks ...")
    qa = sanity_checks(panel, tasks, bench, qa)

    out_panel = os.path.join(BENCH, "wind_hourly.parquet")
    out_tasks = os.path.join(BENCH, "wind_tasks.parquet")
    out_bench = os.path.join(BENCH, "wind_benchmark_quantiles.parquet")
    out_qa = os.path.join(BENCH, "qa_report.json")
    out_man = os.path.join(BENCH, "MANIFEST.json")

    panel.to_parquet(out_panel, engine="pyarrow", compression="zstd", index=False)
    tasks.to_parquet(out_tasks, engine="pyarrow", compression="zstd", index=False)
    bench.to_parquet(out_bench, engine="pyarrow", compression="zstd", index=False)

    with open(out_qa, "w", encoding="utf-8") as f:
        json.dump(qa, f, indent=2, ensure_ascii=False, default=str)

    manifest = {
        "dataset": "GEFCom2014-W (wind track)",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": "https://www.dropbox.com/s/pqenrr2mcvl0hk9/GEFCom2014.zip?dl=1",
        "source_page": "http://blog.drhongtao.com/2017/03/gefcom2014-load-forecasting-data.html",
        "citation": ("Tao Hong, Pierre Pinson, Shu Fan, Hamidreza Zareipour, Alberto Troccoli, "
                     "Rob J. Hyndman (2016). Probabilistic energy forecasting: Global Energy "
                     "Forecasting Competition 2014 and beyond. International Journal of "
                     "Forecasting 32(3), 896-913. doi:10.1016/j.ijforecast.2016.02.001"),
        "builder": os.path.basename(__file__),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "files": {},
    }
    for p in [os.path.join(BENCH, "GEFCom2014.zip"),
              os.path.join(BENCH, "raw", "GEFCom2014-W_V2.zip"),
              os.path.join(BENCH, "raw", "READ_ME_V2.txt"),
              os.path.join(BENCH, "raw", "Provisional_Leaderboard_V2.xlsx"),
              out_panel, out_tasks, out_bench, out_qa]:
        if os.path.exists(p):
            manifest["files"][os.path.relpath(p, BENCH).replace("\\", "/")] = {
                "bytes": os.path.getsize(p),
                "sha256": sha256(p),
            }
    with open(out_man, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print()
    print("wrote:")
    for p in (out_panel, out_tasks, out_bench, out_qa, out_man):
        print(f"  {p}  ({os.path.getsize(p):,} bytes)")
    print()
    print("QA highlights")
    for k in ["n_rows", "rows_per_zone_all_equal", "grid_is_complete_hourly",
              "targetvar_min", "targetvar_max", "targetvar_out_of_unit_interval",
              "targetvar_nan_total", "predictor_nan_total",
              "ws100_run_boundary_ratio", "shear_min_hour", "shear_max_hour",
              "southern_hemisphere_seasonality", "alignment_peak_lag_h",
              "benchmark_vs_climatology_max_abs_diff"]:
        print(f"  {k:42s} {qa[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
