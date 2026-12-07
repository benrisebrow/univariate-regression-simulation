# Oblique-signal regression

The previous study measured the effect of irrelevant inputs and switching relevance. This study examines signals depending on one or two linear projections. Rotating the covariates leaves the distribution, geometry, and realised responses fixed. It changes which directions the observed coordinates expose to the estimator.

The original thin-plate spline, fixed random forest, and 128-unit standard network run without changes. The registered 96 settings cover (d = 2, 3, 5), (n = 500, 2000), and two noise levels, with a 4,000-observation five-dimensional ridge extension. Every setting has 100 paired repetitions and 20,000 independent noisy test observations per repetition. The kink is a neural-friendly control, and the radial quadratic is a smooth control in the five-dimensional spline's polynomial space.

[Table-based report](report.pdf) · [Registered protocol](PROTOCOL.md) · [Run status](STATUS.md)

The neural net earned 20 clear firsts across 42 oblique ridge settings and five across their aligned counterparts. In the five-dimensional low-noise sample of 4,000, it beat both other methods on each of the three oblique shapes. Rotation raised forest MSE by 25.2% on average across matched ridge settings. The network MSE changed by −0.00215 and spline differences stayed within rounding error.

## Reproduction

Run from the repository root.

```bash
uv sync --locked
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked pytest
uv run --locked python -m regstudy.oblique_run --pilot --workers 4
uv run --locked python -m regstudy.oblique_audit --pilot
uv run --locked python -m regstudy.oblique_run --workers 4
uv run --locked python -m regstudy.oblique_audit
uv run --locked python -m regstudy.oblique_analysis
uv run --locked python -m regstudy.oblique_report
```

The main runner reuses complete validated checkpoints. To perform a separate replay, pass a fresh `--output` directory to the runner, then pass the raw file and the same directory to analysis with `--raw` and `--output`. Pass `--results` to the audit and report and specify the report's PDF output with `--output`. The committed raw file can rebuild the tables and PDF without fitting the entire study.

## Results

| Material | Contents |
|---|---|
| [Raw losses](results/raw_losses.csv.gz) · [Audit](results/audit.json) | Per-repetition losses, diagnostic metadata, exact seeds, fit statuses, and saved-seed replays |
| [Performance](results/performance.csv) · [Pairwise intervals](results/pairwise.csv) · [Clear outcomes](results/scenario_outcomes.csv) | Noisy MSE and simultaneous comparisons for all settings |
| [Rotation summaries](results/rotation_summary.csv) · [Setting effects](results/rotation_settings.csv) | Oblique minus aligned MSE and differences of these effects across methods |
| [Neural head-to-head](results/head_to_head_summary.csv) · [Setting effects](results/head_to_head_settings.csv) | Comparisons against the forest and spline, with paired uncertainty |
| [Rank summaries](results/rank_summary.csv) · [All ranks](results/rankings.csv) | Clear and unresolved placements, by dimension and other strata |
| [Spline rotation check](results/spline_equivalence.csv) · [Run manifest](results/run_manifest.json) | Orthogonal equivariance check, code hashes, and execution configuration |

Within each dimension, sample size, and noise level, shapes and presentations share repetitions. The aggregate intervals preserve that dependence.
