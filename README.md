# Univariate regression simulation

This study compares ten regression procedures and a training-mean diagnostic across 25 functions, three training sample sizes, and two Gaussian noise levels. Each of the 150 scenarios uses 200 paired Monte Carlo repetitions with 20,000 fresh noisy test responses per repetition. All procedures share the same training and test observations within a repetition.

[Read the report](report/regression-simulation.pdf) · [Truth gallery](figures/function-gallery.pdf) · [Representative fits](figures/representative-fits.pdf) · [Pre-run protocol](PROTOCOL.md) · [Study status](STATUS.md)

The smoothing spline earned the most clear first places (71 of 150). Local linear regression had the smallest average excess MSE above the scenario leaders, including under equal family weights. Fifty-three scenarios had no clear winner.

The [expanded neural-budget repeat](followup/neural-budget/README.md) uses the same datasets with a 128-unit network and 1,600 Adam updates. Its [focused report](followup/neural-budget/report.pdf) measures the effects of width and training duration.

The [multidimensional follow-up](followup/multidimensional/README.md) compares the spline, forest, and standard network as irrelevant coordinates are added and the relevant coordinates switch across regions. [Text-and-table report](followup/multidimensional/report.pdf)

The [oblique-signal follow-up](followup/oblique-signals/README.md) tests the same three methods on aligned and rotated projections with identical responses. [Text-and-table report](followup/oblique-signals/report.pdf)

The [method-regimes study](followup/method-regimes/README.md) varies transition sharpness and orientation, checks several additional signal families, and tests whether giving the network every training row changes the comparisons. [Text-and-table report](followup/method-regimes/report.pdf)

## Install and test

The commands below use a POSIX shell and [uv](https://docs.astral.sh/uv/). The reference run used Linux and CPython 3.12.14. The Python version is in `.python-version` and `uv.lock` pins the transitive environment. Run from the repository root.

```bash
uv sync --locked
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked pytest
```

For an end-to-end check on two functions, run the smoke configuration. Its namespace keeps all generated datasets separate from the main study and pilot.

```bash
uv run --locked python -m regstudy.simulate --config configs/smoke.json --output results/smoke --workers 2
uv run --locked python -m regstudy.analysis --raw results/smoke/raw_losses.csv.gz --output results/smoke
uv run --locked python -m regstudy.audit --config configs/smoke.json --raw results/smoke/raw_losses.csv.gz
uv run --locked python -m regstudy.report --config configs/smoke.json --results results/smoke \
  --figures results/smoke/figures --output results/smoke/report.pdf
```

## Run and resume the experiment

```bash
uv run --locked python -m regstudy.simulate --config configs/pilot.json --output results/pilot --workers 4
uv run --locked python -m regstudy.audit --config configs/pilot.json --raw results/pilot/raw_losses.csv.gz
uv run --locked python -m regstudy.simulate --config configs/main.json --output results --workers 4
```

The thread settings above keep numerical libraries to one thread per worker. Set `--workers` to suit your machine. Each complete batch of 10 main repetitions is published atomically to `results/checkpoints/`. Repeat the main command after an interruption to validate and reuse completed batches. The local checkpoint manifest checks the configuration and model source. Use a new output directory for modified scientific settings. A clean clone already includes the complete losses for the published study. Use `--output results/reproduction` for an independent full rerun that preserves those losses.

## Rebuild the analysis, figures, and report

These commands use the committed repetition-level results. The report refits only the selected training repetitions to draw the 150 representative fits, using their recorded seeds and the frozen model settings.

```bash
uv run --locked python -m regstudy.analysis
uv run --locked python -m regstudy.gallery
uv run --locked python -m regstudy.report
uv run --locked python -m regstudy.audit --output results/audit.json
```

Add `--figures-only` to the report command to rebuild the standalone representative-fit PDF. The gallery and report accept alternate output paths, and analysis accepts `--raw` and `--output` overrides. The main audit verifies the complete key set, seeds, and loss records and replays eight deterministically selected repetitions.

## Results and provenance

| File | Contents |
|---|---|
| [Raw losses](results/raw_losses.csv.gz) | One row per scenario, repetition, and method. Includes the five seeds, selected tuning and checkpoint metadata, region losses, and fit status |
| [Performance](results/performance.csv) | Mean and median loss, Monte Carlo SE, uncertainty, quantiles, and successful repetition counts |
| [Paired comparisons](results/pairwise.csv) | All 45 simultaneous pairwise intervals in each scenario |
| [Scenario outcomes](results/scenario_outcomes.csv) · [Rankings](results/rankings.csv) | Numerical minima, certified winners, and each method's supported rank interval |
| [Rank summary](results/rank_summary.csv) · [Family-balanced results](results/family_balanced.csv) | Clear placements, unresolved counts, and error above the observed scenario minimum |
| [Representative selection](results/representative_fits.csv) | Selected method, repetition, and seed information for every figure panel |
| [Regional performance](results/regional_performance.csv) | Conditional noisy test loss in predefined regions of three heterogeneous signals |
| [Neural stopping](results/neural_stopping.csv) · [Neural checkpoints](results/neural_checkpoints.csv) | Paired early-minus-fixed effect estimates and stopping metadata summaries |
| [Pilot audit](results/pilot_audit.json) · [Corrected pilot audit](results/pilot_audit_corrected.json) | Coverage and replay checks before and after the spline numerical correction |
| [Run manifest](results/run_manifest.json) | Frozen configuration, source fingerprint, protocol commit, and reference runtime |
| [Tuning endpoints](results/tuning_boundaries.csv) | Selected endpoint counts by method and scenario |
| [Fit failures](results/failures.csv) · [Audit](results/audit.json) | Failed rows if present, coverage checks, and saved-seed replays |

The code separates covariate designs, signal functions, and estimators. The simulation runner handles shared training and test samples, seed streams, checkpoints, and evaluation. Statistical summaries use paired differences. A numerical minimum is highlighted in every scenario with valid fits, while a clear winner requires the simultaneous 95% paired intervals to support superiority against all nine other primary methods.
