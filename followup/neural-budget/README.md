# Expanded neural budget

This is a fully paired repeat of the original univariate regression experiment. It uses all 150 scenarios and all 200 original repetitions per scenario, retaining the original training/test draws and classical results. The neural intervention expands a single ReLU layer from 24 to 128 units and the fixed Adam endpoint from 160 to 1,600 updates. The 24-unit long run and 128-unit short run separate these two interventions. The expanded early-stopping procedure shares the 128-unit long trajectory, with patience increased from 20 to 160 updates.

[Focused report](report.pdf) · [Full repeat report](repeat-report.pdf) · [Representative fits](representative-fits.pdf) · [Follow-up protocol](PROTOCOL.md) · [Run status](STATUS.md)

Expanded fixed stopping lowered mean test MSE by 12.2%. More updates at the original width explained a larger improvement than more width at the original update count. Local linear regression still had the smallest mean excess MSE, and the spline still had the most clear first-place finishes.

## Reproduce the follow-up

Run from the repository root with the same locked Python environment as the original study.

```bash
uv sync --locked
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked pytest
uv run --locked python -m regstudy.neural_budget_run --pilot --workers 4
uv run --locked python -m regstudy.neural_budget_run --pilot --audit
uv run --locked python -m regstudy.neural_budget_run --workers 4
uv run --locked python -m regstudy.neural_budget_run --audit
```

The main command checkpoints batches of ten and resumes on invocation. It validates the SHA-256 of the original raw MSE archive before running. The follow-up re-evaluates neural predictions on the original 20,000 noisy test observations per repetition and copies every unchanged classical and mean row field for field. A clean clone contains the published losses. To run a separate replay while preserving the copy of the published data, add `--output /tmp/neural-budget-reproduction` and pass that same output to the audit command.

Rebuild all tables and figures from the published losses.

```bash
uv run --locked python -m regstudy.neural_budget_analysis
uv run --locked python -m regstudy.neural_budget_report
uv run --locked python -m regstudy.report --neural-budget \
  --results followup/neural-budget/results --figures followup/neural-budget \
  --output followup/neural-budget/repeat-report.pdf
```

## Results

| Artifact | Contents |
|---|---|
| [Replacement study](results/raw_losses.csv.gz) | Expanded early/fixed rows and the original classical and sample-mean rows |
| [Diagnostic checkpoints](results/diagnostic_losses.csv.gz) | Fixed losses from the wide-short and narrow-long models |
| [Paired effects](results/budget_summary.csv) · [Scenario-level intervals](results/budget_scenarios.csv) | Width, duration, interaction, stopping and classical head-to-head comparisons |
| [Rank movement](results/budget_rank_changes.csv) · [Expanded ranking](results/rank_summary.csv) | Original versus expanded results using the same paired rank rule |
| [Expanded performance](results/performance.csv) · [Representative selections](results/representative_fits.csv) | Scenario summaries and the seeds of every plotted fit |
| [Training paths](results/budget_training_paths.csv) · [Stopping checkpoints](results/budget_checkpoint_changes.csv) | Training and validation MSE at fixed epochs, and stopping behaviour |
| [Run manifest](results/run_manifest.json) · [Audit](results/audit.json) | Replayed design, source and input hashes, runtime, and exact replay checks |

The main ranking uses the same 45-comparison family per scenario as the original study. The follow-up uses a separate 14-comparison family for its scenario-level intervals. Overall and stratified mean differences average scenario means with equal weights and use ordinary 95% intervals.
