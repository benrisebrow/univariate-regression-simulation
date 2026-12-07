# Multidimensional regression with changing relevance

This follow-up repeats six shapes from the original study across 2, 3 and 5 dimensions. The fixed-coordinate controls measure sensitivity to irrelevant inputs. The two-region comparisons keep a common taper and branch shapes while changing which response coordinates matter. The extra five-dimensional layouts allow two response coordinates per interior and include a case where all five coordinates matter somewhere.

The only competitors are a joint thin-plate regression spline, the original fixed random forest and the unchanged 128-unit, 1,600-update standard neural network with a multidimensional input layer. The study uses 348 settings, 100 paired repetitions and 20,000 fresh noisy test observations per repetition. The [run status](STATUS.md) records the pilot timings and replication decision.

[Text-and-table report](report.pdf) · [Registered protocol](PROTOCOL.md) · [Run audit](results/audit.json)

The forest recorded 242 clear firsts across 348 settings. Padding the fixed signal from two to five dimensions increased mean test MSE by 3.0% for forest, 21.7% for spline, and 60.1% for the neural network. In five dimensions, switching relevance lowered the aggregate mean for all three methods, and the neural error rose specifically in the boundary band.

## Reproduction

Run these commands from the repository root.

```bash
uv sync --locked
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked pytest
uv run --locked python -m regstudy.multidim_run --pilot --workers 4
uv run --locked python -m regstudy.multidim_audit --pilot
uv run --locked python -m regstudy.multidim_run --workers 4
uv run --locked python -m regstudy.multidim_audit
uv run --locked python -m regstudy.multidim_analysis
uv run --locked python -m regstudy.multidim_report
```

The main runner reuses validated checkpoints. Its manifest checks the configuration and scientific source hashes. For a separate run, pass a fresh `--output` directory to the simulator, pass it as `--results` to the audit, and pass its raw filename and output directory to analysis with `--raw` and `--output`. Pass that directory to the report with `--results` and choose a new PDF path with `--output`. The shipped raw file permits rebuilding the analyses and report without fitting the full study again. The audit also replays eight reproducibly selected paired cases.

## Results

| Artifact | Content |
|---|---|
| [Raw losses](results/raw_losses.csv.gz) | All method losses, shared seeds, regional counts, tuning and failure statuses |
| [Performance](results/performance.csv) · [Head-to-head intervals](results/pairwise.csv) | Mean, median, Monte Carlo SE and simultaneous paired intervals for all settings |
| [Outcomes](results/scenario_outcomes.csv) · [Ranks](results/rankings.csv) · [Rank summary](results/rank_summary.csv) | Numeric minima, clear finishes and unresolved ranks |
| [Setting contrasts](results/contrast_settings.csv) · [Block-aware summaries](results/contrast_summary.csv) | Fixed padding, switching padding, stable-to-switching effects and comparisons of switching costs |
| [Regional performance](results/regional_performance.csv) | Noisy MSE and test counts by interior or boundary |
| [Spline diagnostics](results/spline_diagnostics.csv) · [Extreme losses](results/extreme_losses.csv) · [Failures](results/failures.csv) | Tuning and fit diagnostics, including the keys needed to replay atypical results |
| [Pilot run time](results/pilot_manifest.json) · [Main manifest](results/run_manifest.json) | Configuration, scientific source fingerprints and measured compute requirements |

The matched comparisons share a paired repetition block across shapes, layouts and dimensions at the same sample size and noise. Aggregate intervals preserve that dependence. The main estimates retain all valid test losses.
