# Protocol for the oblique-signal regression follow-up

Test where the same three estimators from the preceding multidimensional study predict well when a regression signal depends on one or two linear projections. ReLU units can represent a hinge along an arbitrary direction and can approximate a smooth one-dimensional function by summing hinges along that direction. A forest's partitions use coordinate thresholds. The experiment measures how those properties translate into noisy out-of-sample MSE at a fixed network width and optimisation budget. The prior studies motivated the design. This protocol is fixed before pilot results.

## Paired design

Let Z be uniform on the d-dimensional unit ball, with d in {2, 3, 5}. To sample it, draw n rows of d independent standard normals, divide each by its Euclidean norm, and multiply it by an independent uniform radius draw raised to the power 1/d. After the covariates draw independent N(0, σ²) noise from the same data stream. Use the same latent positions and response arrays for both coordinate systems in a rotation pair. In the aligned presentation use X = (Z + 1)/2. In the oblique presentation use X = (ZQ + 1)/2, using the row-vector convention. Let v = e₁ − (1,…,1)/√d and Q = I − 2vvᵀ/(vᵀv). This symmetric orthogonal transformation sends e₁ to (1,…,1)/√d. It keeps distances and the joint covariate distribution fixed, and mixes the relevant directions among the observed coordinates. All observed coordinates remain between zero and one.

| Shape | Raw signal on the latent coordinates | Presentations |
|---|---|---|
| Kink | abs(z₁ − 0.15) | Aligned and oblique |
| Wave | sin(2π z₁) | Aligned and oblique |
| Sum of two ridge functions | tanh(5z₁) + 0.7 sin(2π z₂) | Aligned and oblique |
| Radial quadratic | Σⱼ zⱼ² | Aligned only |

The kink is exactly representable by two ReLU units and an affine output. The wave and ridge sum have smooth nonpolynomial structure. The radial quadratic is a separate control and belongs to the polynomial null space of the five-dimensional spline. The radial control has only one presentation because its signal is invariant under rotations.

Standardise every shape to mean zero and variance one under the dimension-specific ball distribution. The one-coordinate marginal density is (1 − t²)^((d − 1)/2) / B(½, (d + 1)/2) on [−1, 1]. Use adaptive quadrature for the needed one-coordinate moments with absolute and relative tolerances 10⁻¹², splitting the kink integral at 0.15. Reflections in the first coordinate give covariance zero between the odd terms in the ridge sum, and both terms have mean zero. For the radial signal use first and second moments d/(d+2) and d/(d+4). Every data block uses a separate training and 20,000-observation test draw. Responses are the standardised signal plus noise. For each shape, compute a single training Y and test Y before its prediction procedures see either presentation.

Use n = 500 and 2,000 and σ = 0.25 and 1 for all dimensions and shapes. Also run n = 4,000 for the three ridge shapes in d = 5 at both noise levels, with both presentations. This gives 96 settings. Use 100 independent repetitions within each (d, n, σ) cell, matching the preceding study. Shapes and presentations within a cell and repetition share positions and realised noise; all cells have independent data streams.

Use master seed 20261207. The main namespace is 5 and pilot namespace is 6. Derive each stream via NumPy SeedSequence with the key (master seed, namespace, d, n, 100σ, zero-based repetition, stream). Stream identifiers 0 through 4 are training, test, spline, random forest and neural. Use unsigned 64-bit seeds for PCG64 data generation and neural initialisation, and unsigned 32-bit seeds for sklearn forest fitting. The spline does not use its stored seed. The seed of each estimator is common to both presentations and all shapes of a repetition block.

## Methods

Use the locked implementations from the multidimensional study at commit c2daf77. Every estimator receives the full d-dimensional covariate array in the selected presentation and the noisy training responses.

- The joint thin-plate regression spline uses deterministic training centres, penalty orders 2, 2 and 3 at d = 2, 3 and 5, basis limits 36, 48 and 72, and the original scaled GCV grid and polynomial limit. Use the original rank and tie conventions.
- The fixed random forest uses the original 64 bootstrap trees, all coordinates as split candidates, squared-error splitting, and minimum leaf size three. The original exact spatial permutation for query evaluation is inverted before scoring.
- The fixed network uses one 128-unit fully connected ReLU layer, 1,600 full-batch Adam updates, learning rate 0.01, the original binary64 kernel and fan-in initialisation, and the original seeded 80/20 split. Predict from update 1,600. Its validation MSE serves as a diagnostic. The network sees the original rescaled inputs from its implementation and receives no true directions.

Use test MSE on the independent noisy response as the primary loss. Record training and validation MSE for the network, GCV and effective degrees of freedom for the spline, and all failures and settings. All fitting choices are training-only. The exact same method code runs in both coordinate presentations.

## Planned statistical analyses

For each setting compute mean and median test MSE, Monte Carlo standard error, and the three paired Student-t confidence intervals using a Bonferroni family level of 95%. Use repetitions common to all three methods for ranking. A clear first place has the lowest numeric mean and a simultaneous paired interval in its favour against each competitor. Certify a later rank only when its supported rank interval has one position. Report unresolved cases and distinguish numerical leaders from clear wins.

For each ridge case estimate oblique minus aligned MSE for each method and every difference in that effect between methods. Use identical complete paired support across both presentations and all three methods within a setting. A positive rotation effect denotes an increase in error under the rotated inputs.

Also directly compare network minus forest and network minus spline by presentation, overall and by d, n, σ and shape. Give clear superiority counts from the primary simultaneous intervals and calculate signed effect sizes, including percent of the reference mean. Include the radial control in the per-setting tables and its separately labelled strata. Identify any pooled summaries that include the radial case. Report full-study and orientation-specific win counts.

For aggregate inference average constituent effects within each shared (d, n, σ, repetition) block on its common complete support. Combine independent cell means using weights proportional to their constituent setting counts and a Welch–Satterthwaite 95% interval. Report contributing settings and support. Secondary intervals are descriptive and do not certify ranks.

Audit the spline rotation property. Its Euclidean kernel, centre rule and polynomial space are invariant to orthogonal change of coordinates in exact arithmetic. Run both presentations through the normal estimator. Report maximum paired absolute MSE discrepancy and counts above 10⁻⁸ times max(1, aligned MSE). This is a numerical diagnostic, separate from the primary comparisons. Investigate all recorded fit failures or material discrepancies and retain all valid results.

## Pilot, output, and publication

Run two independent pilot repetitions per setting before the main experiment. Validate population moments, preservation of distances, response pairing, seeded replays, and basis and optimiser stability. Benchmark runtime without changing the scientific design based on pilot outcomes.

Save resumable atomic work units and all tidy repetition losses. Produce a text-and-table PDF with the test design, methodological continuity, paired rotation and neural head-to-head results, radial control, and all setting-level results. Rebuild the tables and report under the locked environment, audit independent saved-seed replays and coverage, and verify the final GitHub commit. Keep previous studies intact.
