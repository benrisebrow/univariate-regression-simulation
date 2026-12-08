# Protocol for comparing regression methods across signal regimes

Use the same three fitted estimators as the oblique-signal and multidimensional studies to find how relative prediction error depends on signal sharpness, axis alignment, sample size, noise, and dimensionality. The earlier studies motivate the design. This protocol, including the comparator settings, was fixed before any pilot outcomes.

The main questions concern whether gradual rotation erodes the forest's advantage more than that of the other methods, whether a sharp transition changes that effect, and whether the observations carry over to joint signals outside the transition family. A secondary comparison tests whether giving the same neural architecture all training observations materially changes its results in selected settings.

## Signal designs

Draw Z uniformly in the d-dimensional unit ball, with d in {2, 5}, using independent standard normals normalised to unit length, times an independent U^(1/d) radius. The response uses the standardised latent signal f(Z). A presentation exposes X = (ZQ + 1)/2, using the row-vector convention, and keeps every latent response fixed.

- Aligned uses Q = I.
- Oblique uses the symmetric Householder reflection sending e₁ to (1,…,1)/√d. Write θ_d = acos(1/√d).
- Partial rotation uses the Householder reflection sending e₁ to (cos(θ_d/2), sin(θ_d/2)/√(d−1), …, sin(θ_d/2)/√(d−1)). These angles are about 22.5° and 31.7° in the two dimensions studied. The full angles are 45° and about 63.4°.
- Invariant uses Q = I and labels a radial signal with no axis presentation comparison.

The matched transition family holds the boundary at z₁ = 0.15 and uses all three presentations for each of the following raw signals.

| Shape | Signal |
|---|---|
| Smooth transition | tanh(2(z₁ − 0.15)) |
| Sharp transition | tanh(12(z₁ − 0.15)) |
| Jump | 1 for z₁ ≥ 0.15 and −1 otherwise |

Keep these three further shapes as checks on how the transition-family findings transfer.

| Shape | Raw signal | Presentations |
|---|---|---|
| Quadrants | sign(z₁) sign(z₂), with zero assigned +1 | Aligned and oblique |
| Two ridges | log(cosh(4z₁)) + 0.6 sin(πz₂) | Aligned and oblique |
| Radial Gaussian | exp(−3 Σⱼ zⱼ²) | Invariant |

Standardise every signal to population mean zero and variance one separately in each dimension. Use the beta-weighted one-coordinate marginal density from the oblique protocol, with absolute and relative quadrature tolerances 10⁻¹² and a break at 0.15 for the jump. Sign symmetry yields mean zero and variance one for quadrants. The odd sinusoidal term is orthogonal to the even first term in the two-ridge signal by reflection in z₂. For radial moments use W = Σⱼ zⱼ² with density (d/2)W^(d/2−1) on [0,1]. Use the same fixed standardisation in all presentations of a signal.

## Data, pairing, and seeds

Cross 14 shape-and-presentation combinations with d ∈ {2,5}, n ∈ {500,2000}, and σ ∈ {0.25,1.0}, giving 112 settings. Use 100 repetitions per setting, matching the preceding studies. Each dimension and repetition has a shared data block. Draw one maximum-size dataset, use its first 500 rows for the smaller fit, and score both sizes on the same independent set of 20,000 test rows. Draw standard normal errors independently of covariates and multiply them by σ. The standard errors, designs, and signal evaluations are shared across noise levels, shapes, and presentations as applicable. Within an angle comparison Y and f are the same arrays.

Master seed 20261207 and namespaces 7 (main) and 8 (pilot) are fixed. Data keys for NumPy SeedSequence are (master, namespace, dimension, repetition, stream), with stream 0 training and stream 1 test. Use PCG64 with uint64 seeds. Draw all normals and radii for the covariates before drawing the standard errors. Model keys append sample size before the stream, giving (master, namespace, dimension, repetition, n, stream), with streams 2 spline, 3 forest, and 4 neural. Use uint32 for forest and uint64 for neural and unused spline seed. Paired fits share their model seed across shapes, presentations and noise levels. Data blocks are independent across dimensions and repetitions.

Record mean squared loss on the noisy test responses as the primary measure. Also record mean squared loss against the known signal at the same test coordinates. This secondary quantity measures prediction error apart from new test noise. The truth, rotation and active-coordinate identities are absent from estimator fitting and tuning.

## Primary estimators and a training-count check

Reuse the exact multidimensional estimator implementations from commit 41dec47. The joint thin-plate spline uses the original deterministic basis and GCV penalty selection. At d = 2 use order 2 and at most 36 basis functions, and at d = 5 use order 3 and at most 72. The forest uses 64 original bootstrap trees, all coordinates as split candidates and minimum leaf size three. The standard network uses one 128-unit ReLU hidden layer, 1,600 full-batch Adam updates with learning rate 0.01, and the inherited seeded 80/20 split. Train on 80% and predict at the fixed endpoint in all primary settings. Validation MSE is descriptive. The spline and forest use the complete training set. Record effective degrees of freedom or training diagnostics and the original seed for each fit.

For a separate sensitivity check in five dimensions at n = 2,000, use the same architecture, initial weights, optimisation settings and seed to train the network on all observations. Use the full seeded permutation in its original order. Do this at both noise levels for the oblique smooth transition, aligned jump, aligned quadrants, and invariant radial Gaussian. The eight sensitivity settings serve to test the training-count difference. Their network losses are stored separately and do not enter primary ranks.

## Estimands and comparisons

For each setting and method report noisy and signal MSE, with the mean, median and Monte Carlo standard error, and retain suitable diagnostics and all failures. The primary winner uses noisy test MSE. Rank on repetitions complete across the three methods, and use simultaneous paired Student-t intervals with Bonferroni correction for the three pairs within a setting. Certify a clear first place when the lowest numerical mean has both relevant upper bounds below zero. Certify a later rank when the supported interval of positions is a singleton. Keep unsettled ranks visible.

With signal variance one, predefine 0.02 noisy MSE as a reporting margin. A practical clear win requires that both simultaneous upper bounds for the leading method's loss differences fall strictly below −0.02. A near-best count describes settings within 0.02 of the observed minimum and does not imply certified superiority. Report effect sizes, paired head-to-head comparisons, clear and practical wins, and error above the numerical minimum. Keep thresholds fixed once registered.

For noisy and signal MSE, compare the two rotations with alignment in the transition family, full rotation with alignment for quadrants and two ridges, sharp transition and jump with the smooth transition at each presentation, and 2,000 with 500 training rows on the same test observations. Compare each change across methods. Setting-level planned contrasts use nominal paired intervals on repetitions common across the constituent settings and methods. Include support and separate the transfer checks from the main transition family. The spline's Euclidean basis and polynomial space are rotation invariant in exact arithmetic. Check saved noisy and signal MSE discrepancies for each pair with tolerance 10⁻⁸ times max(1, absolute aligned MSE).

For aggregates, weight constituent settings equally. First average constituent effects within a shared dimension/repetition block with complete support. Combine dimension means using weights proportional to the supported setting counts and sum their independent Monte Carlo variances. Use Welch–Satterthwaite 95% intervals. This preserves dependencies across sample sizes, noise levels and signal cases in the same dimension. Report support and strata including n, σ and d. Use the same block rule for full-data network contrasts versus the original network, forest and spline. Treat the secondary intervals as descriptive and keep them outside primary ranking decisions.

## Pilot, final audit, and report

Use two pilot repetitions across all settings and sensitivity cases in the separate pilot namespace. Validate signal moments, rotation and noise pairing, seeded reproducibility, optimisation, coverage and the checkpoint workflow. Measure runtime for reproducibility. Keep all registered choices fixed.

Save atomic resumable work units and all valid primary and sensitivity losses. Audit independent saved-seed replays, raw key counts, covariance-aware contrasts and isolation of signal information from the fits. Rebuild all tables and the figure-free PDF from the saved losses and locked environment. Summarise what the earlier studies and this experiment say about when each method predicts well, keeping the study designs distinct. Publish complete data, code, tests and report on GitHub after validation.
