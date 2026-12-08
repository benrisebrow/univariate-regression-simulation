# When the three regression methods work well

This study varies transition sharpness and orientation using paired observations and responses. It compares the same thin-plate spline, fixed random forest, and standard neural network used in the multidimensional and oblique-signal studies. The additional signals test whether results carry over to interacting thresholds, two-ridge structure, and a nonpolynomial radial surface. A separate set of eight settings tests the same neural architecture trained on the full training set.

The 112 settings use dimensions 2 and 5, 500 or 2,000 training rows, noise SD 0.25 or 1, and 100 repetitions with 20,000 independent noisy test observations. Test MSE is primary. Signal MSE measures error against the known signal on the same test inputs.

[Table-based report](report.pdf) · [Registered protocol](PROTOCOL.md) · [Run status](STATUS.md)

## What the experiment found

- **Spline.** It led in 22 of 24 broad transitions, 13 of 16 smooth two-ridge settings, and seven of eight radial Gaussian settings. At the higher noise level it led in 42 of 56 settings.
- **Forest.** It led in 13 of 16 aligned jump and quadrant settings. Across the matched transitions, partial and full rotation increased its mean test MSE by 0.0720 and 0.0980, respectively.
- **Neural network.** It led in 10 of 16 fully rotated jump and quadrant settings and in none of the 24 broad transitions. It led in 23 settings at lower noise and five at higher noise. Giving it the full training sample in eight checks reduced its own mean test MSE by 0.0467, or 6.0%, and preserved the lowest-MSE method in each check.

The following examples all use five dimensions, 500 training observations and noise SD 0.25. Entries are mean noisy test MSE. Each bold value has a supported lead of more than 0.02 over both competitors. Within each rotation pair, the responses are identical and only the input axes change. The jump and broad transition share the same threshold and direction in their rotated presentations.

| Signal | Spline | Forest | Neural network |
|---|---:|---:|---:|
| Aligned jump | 0.3309 | **0.0728** | 0.3189 |
| Rotated jump | 0.3309 | 0.4099 | **0.2677** |
| Rotated broad transition | **0.0776** | 0.1828 | 0.1481 |
| Aligned quadrants | 0.5535 | **0.1738** | 0.5289 |
| Rotated quadrants | 0.5535 | 0.6515 | **0.4985** |

## Reproduce the study

Run from the repository root.

```bash
uv sync --locked
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked pytest
uv run --locked python -m regstudy.regime_run --pilot --workers 4
uv run --locked python -m regstudy.regime_audit --pilot
uv run --locked python -m regstudy.regime_run --workers 4
uv run --locked python -m regstudy.regime_audit
uv run --locked python -m regstudy.regime_analysis
uv run --locked python -m regstudy.regime_report
```

The full simulator resumes from validated checkpoints. For a separate replay, pass a new `--output` directory to the runner, use `--results` with the audit, then pass the saved primary and sensitivity files to analysis using `--raw` and `--sensitivity` and the same directory with `--output`. The report accepts `--results` and `--output`. The committed loss files can rebuild the tables and report without fitting every model again.

## Saved results

| Material | Contents |
|---|---|
| [Primary losses](results/raw_losses.csv.gz) · [Full-data network losses](results/sensitivity_losses.csv.gz) | Both MSE outcomes, seeds, tuning and status for each repetition |
| [Performance](results/performance.csv) · [Pairwise intervals](results/pairwise.csv) | Setting-level MSE summaries and simultaneous paired comparisons |
| [Setting decisions](results/scenario_outcomes.csv) · [Rank summary](results/rank_summary.csv) | Clear and practical wins, ranks, and error above the observed minimum |
| [Planned effects](results/contrast_summary.csv) · [Setting effects](results/contrast_settings.csv) | Paired rotation, sharpness and sample-size changes for noisy and signal MSE |
| [Head-to-head comparisons](results/head_to_head_summary.csv) · [Training share](results/sensitivity_summary.csv) | Direct comparisons and the separate full-data sensitivity check |
| [Spline rotation check](results/spline_equivalence.csv) · [Audit](results/audit.json) · [Run manifest](results/run_manifest.json) | Geometry, coverage, exact replays and scientific fingerprints |

Across n, σ, shapes and presentations, repetition draws are matched within each dimension. Aggregate uncertainty keeps those repeated scores together. The 0.02 practical margin refers to outcome variance one.
