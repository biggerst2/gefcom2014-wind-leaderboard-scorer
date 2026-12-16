# GEFCom2014 wind-track leaderboard scorer

## What it is

A small, self-checking harness for the wind track of the Global Energy Forecasting Competition 2014 (GEFCom2014-W). It does two things:

1. `gefcom_build_dataset.py` turns the official competition archive into a tidy hourly panel (10 wind farms x 17,544 hours), a task-window table and a compact copy of the shipped naive benchmark, and writes a machine-readable QA report.
2. `gefcom_scoring.py` scores any 99-quantile submission exactly the way the competition did: pinball loss averaged over quantiles, hours and zones, a weekly rating against the benchmark, and the linearly weighted final rating over the 12 evaluation weeks.

I built it as an external yardstick: a public dataset where my own forecasting methods could later be compared against a published leaderboard under the competition's own rules. The scoring rules come from Hong, Pinson, Fan, Zareipour, Troccoli and Hyndman (2016), "Probabilistic energy forecasting: Global Energy Forecasting Competition 2014 and beyond", International Journal of Forecasting 32(3), 896-913, sections 3.2 and 3.3.

## Architecture

This is not a model. It is a data builder and a scoring library.

- Loss: pinball loss for quantile levels a/100, a = 1..99 (`pinball_loss`, `gefcom_scoring.py`).
- Weekly rating: `rating_k = 1 - pinball_team_k / pinball_benchmark_k` for the 12 evaluation weeks (tasks 4 to 15).
- Final rating: `sum_k w_k * rating_k` with `w_k = k / 78` (the last week weighs 12 times the first, weights sum to one).
- Benchmark: the official naive benchmark files are used as the denominator. `climatology_benchmark` re-derives them from first principles: per zone and task, the 99 empirical quantiles (numpy `method="linear"`, R type 7) of all target values observed up to the task's training cut-off, held constant over the forecast month.
- Missing observations: dropped by default (`nan_policy="drop"`); `"zero"` and `"raise"` are available for sensitivity checks.
- The builder asserts three invariants of the source and fails loudly if any breaks: the explanatory weather variables handed out for month M are bit-identical to those later in the training file, training files are append-only, and the benchmark is constant within each (task, zone).
- The builder also measures, from the data itself, that the NWP series is stitched from daily 00 UTC runs (lead 1-24 h, a step discontinuity into hour 01), that the file clock is UTC (diurnal wind-shear minimum at file hour 03 in all 10 zones), and that the weather-to-power correlation peaks at lag 0 to +1 h.

## What I ran and what happened

- The self-test in `gefcom_scoring.py` checks the pinball primitive against the literal paper formula, that a perfect forecast scores 0, that the benchmark scored against itself rates exactly 0 every week, that the 12 published weekly benchmark pinball scores are reproduced from the data (accepted within 2e-4 absolute), that the published final wind-track ratings are reproduced from the official per-week scores in `Provisional_Leaderboard_V2.xlsx` (accepted within 1e-12; the top five are also checked by name, from kPower 0.566125 to Yao Zhang 0.547209), that the climatology re-derivation matches the shipped benchmark (accepted within 5e-3), and several submission-format guard rails.
- My working notes from the build (August 2026) record the self-test passing, the published ratings reproduced to about 1e-16, the shipped benchmark reproduced by the climatology to a maximum absolute error of 1.6e-3 (mean 3.5e-4) over all 150 (task, zone) pairs, and the published weekly benchmark scores reproduced to at most 0.21 % relative error under the drop policy. No policy for missing observations reproduces all 12 published benchmark values exactly, so replication ratings should be quoted to two decimals in percent, no further.
- `results/qa_report.json` is the QA report the builder wrote: grid completeness, target range, 175 missing targets (mostly a zone-3 outage in July to September 2013 and the last month), southern-hemisphere seasonality, the run-boundary ratio (1.85) and the lag-correlation profile.
- No forecasting model was scored with this harness. It is tooling only; I make no leaderboard claim.

## Repository layout

```
gefcom_build_dataset.py   archive -> tidy parquet panel, task table, compact benchmark, QA report, manifest
gefcom_scoring.py         pinball loss, task and submission scoring, climatology benchmark, self-test
results/qa_report.json    QA report produced by the builder (aggregate statistics only)
requirements.txt
```

## How to run

Dependencies: Python 3.10 or newer, `numpy`, `pandas`, `pyarrow`, and `openpyxl` (for reading the leaderboard workbook in the self-test).

The competition data is not included and is not redistributed here. Get `GEFCom2014.zip` from the organiser's public link given on Tao Hong's blog post "GEFCom2014 load forecasting data" (blog.drhongtao.com, March 2017). The archive has no formal licence; the stated term is to cite the paper above.

Put the zip in a folder and point the scripts at it (default `./data/gefcom2014`):

```
export GEFCOM_DIR=path/to/gefcom2014      # folder holding GEFCom2014.zip
python gefcom_build_dataset.py            # extracts the wind track, writes the parquet files, QA report and manifest
python gefcom_scoring.py --self-test      # add --quiet for less output
```

Scoring your own forecasts (a frame with `zone`, `timestamp`, `q01`..`q99` for every zone-hour of tasks 4 to 15):

```python
from gefcom_scoring import score_submission
result = score_submission(my_forecasts)
print(result.summary())
```

`score_submission` reports two ratings: one using the competition's published benchmark scores as denominators (comparable to the published table) and one using the benchmark re-scored by this harness (internally consistent). They differ by under 0.3 %.

Leakage rules the panel is built to support: never use the target at or after a task's forecast start; the weather variables for the whole forecast month are legal (contestants had them); use tasks 1 to 3, the competition's trial period, as the development set.

## Limitations

- Scoring only; there is no forecasting model here.
- The organisers' handling of missing observations is undocumented, so the published weekly benchmark scores are reproduced closely but not exactly (at most 0.21 % relative).
- The R type-7 quantile estimator for the benchmark is indicated by the data, not proven: other estimators are only slightly worse.
- Ranking adjustments the organisers made for missing or invalid entries are competition administration and are not implemented.
- The paths in the scripts read the `GEFCOM_DIR` environment variable; the raw extraction needs about 650 MB of disk.
