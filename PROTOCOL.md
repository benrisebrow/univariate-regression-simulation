# Protocol for the univariate regression simulation

The study compares finite-sample prediction for a fixed collection of 25 regression functions under a uniform covariate design. The main experiment uses 200 independent repetitions in every combination of function, n ∈ {100, 500, 2000}, and σ ∈ {0.25, 1.00}, giving 150 scenarios and 30,000 shared datasets. A permanently separate pilot verifies correctness, numerical stability, parallel execution, storage, and runtime. The pilot uses two repetitions of linear, staircase, sharp cusp, W₀.₅₀, and three-regime composite at all six n–σ combinations. A two-function mechanical smoke configuration uses 512 test observations. The main experiment and pilot use 20,000 per repetition. If the 200-per-scenario design proves infeasible, retain at least 100 for every method and document the constraint in STATUS.md before treating any smaller run as final.

## Data generation and estimand

Draw independent training and test covariates X ∼ Uniform[0,1] and errors ε ∼ N(0, σ²), then set Y = f(X) + ε. All methods share exactly the same training rows and the same test rows, inclusive of realized test noise, within each repetition. The primary loss is the mean of (Y_test − prediction)² over the 20,000 independent test observations. Conditional losses within predefined regions are secondary diagnostics. Every fit, tuning decision, and stopping decision uses training data alone, including any internal validation set. The truth generates responses, defines signal standardisation, and supplies plot overlays.

For raw curve g, define f(x) = (g(x) − μ)/s where μ = ∫₀¹ g(x) dx and s² = ∫₀¹ (g(x) − μ)² dx. The constant stays exactly zero, with centre 0 and scale 1. Integrate with breakpoints at known irregularities, using absolute and relative tolerances of 10⁻¹² for adaptive QUADPACK. For curves involving a finite Weierstrass sum, use composite 8-point Gauss–Legendre quadrature over 16,384 equal panels augmented by piecewise boundaries. The fitted models are given raw training X and the resulting noisy Y.

## Function definitions

Families below also define the equal-weight family summary. Monotone indicates a globally monotone function, including the constant. The isotonic procedure is increasing for every scenario.

| Function | Family | Continuous | Monotone | Raw definition and feature |
|---|---|---|---|---|
| Constant | Simple parametric | Yes | Yes | 0, the null signal |
| Linear | Simple parametric | Yes | Yes | x, exact first-degree signal |
| Quadratic | Simple parametric | Yes | No | (x − 0.5)², smooth turn |
| Cubic | Simple parametric | Yes | No | (x − 0.2)(x − 0.5)(x − 0.8), changing curvature |
| Sigmoid | Smooth | Yes | Yes | tanh(8(x − 0.5)), monotone saturation |
| Low-frequency sinusoid | Smooth | Yes | No | sin(2πx), one broad oscillation |
| High-frequency sinusoid | Smooth | Yes | No | sin(12πx), six oscillations |
| Interior Gaussian bump | Smooth | Yes | No | exp(−(x − 0.55)²/(2·0.03²)), narrow interior peak |
| Boundary Gaussian bump | Smooth | Yes | No | exp(−(x − 0.04)²/(2·0.03²)), narrow peak near the boundary |
| Monotone staircase | Discontinuous | No | Yes | Starts at 0 and has upward jumps of (0.30, 0.65, 0.25, 0.80, 0.50) at (0.12, 0.29, 0.46, 0.72, 0.89), with right-continuous values |
| Blocks | Discontinuous | No | No | Donoho–Johnstone signed jumps, defined below |
| Kink | Local irregularity | Yes | No | abs(x − 0.45), continuous change in slope |
| Sharp cusp | Local irregularity | Yes | No | abs(x − 0.40)^0.3, highly concentrated cusp |
| Mild cusp | Local irregularity | Yes | No | abs(x − 0.40)^0.7, less concentrated cusp |
| Doppler | Local irregularity | Yes | No | √(x(1 − x)) sin(2π·1.05/(x + 0.05)), chirp with position-dependent frequency |
| HeaviSine | Discontinuous | No | No | 4 sin(4πx) − sign(x − 0.3) − sign(0.72 − x), sinusoid with two jumps |
| Bumps | Local irregularity | Yes | No | Donoho–Johnstone peaks of varying width, defined below |
| Nearly monotone | Smooth | Yes | No | x + 0.06 sin(8πx), increasing trend with local reversals |
| W₀.₂₅ | Rough | Yes | No | W₀.₂₅(x), relatively strong high-frequency terms |
| W₀.₅₀ | Rough | Yes | No | W₀.₅₀(x), intermediate decay |
| W₀.₇₅ | Rough | Yes | No | W₀.₇₅(x), more rapid decay |
| Linear to rough | Heterogeneous | Yes | No | x for x < 0.5, 0.5 + 0.25 V₀.₅(2x − 1) otherwise |
| Two local roughness regimes | Heterogeneous | Yes | No | 0.25 V₀.₇₅(2x) for x < 0.5, 0.25 V₀.₂₅(2x − 1) otherwise |
| Trend plus rough component | Heterogeneous | Yes | No | x + 0.25 W₀.₅(x), global trend plus multiscale signal |
| Three-regime composite | Heterogeneous | No | No | x on [0, 0.34), 0.34 on [0.34, 0.45), 0.58 on [0.45, 0.56), 0.46 on [0.56, 0.67), and 0.46 + 0.25 V₀.₅((x − 0.67)/0.33) on [0.67, 1] |


Let t = (0.10, 0.13, 0.15, 0.23, 0.25, 0.40, 0.44, 0.65, 0.76, 0.78, 0.81).

- Blocks is Σⱼ aⱼ(1 + sign(x − tⱼ))/2 with a = (4, −5, 3, −4, 5, −4.2, 2.1, 4.3, −3.1, 2.1, −4.2).
- Bumps is Σⱼ bⱼ(1 + abs((x − tⱼ)/wⱼ))⁻⁴ with b = (4, 5, 3, 4, 5, 4.2, 2.1, 4.3, 3.1, 5.1, 4.2) and w = (0.005, 0.005, 0.006, 0.01, 0.01, 0.03, 0.01, 0.01, 0.005, 0.008, 0.005).
- sign(0) = 0 for Blocks and HeaviSine. Canonical functions follow Donoho and Johnstone (1994), *Ideal spatial adaptation by wavelet shrinkage*, Biometrika 81(3), 425–455, and the WaveLab-derived numerical definitions. [Article](https://doi.org/10.1093/biomet/81.3.425) · [Numerical definitions](https://github.com/gpeyre/numerical-tours/blob/master/matlab/toolbox_signal/load_signal.m#L139-L168)
- Wα(u) = Σⱼ₌₀¹⁰ 2^(−αj) cos(2π·2ʲu), a finite Weierstrass-type approximation. Vα(u) = Wα(u + 1/3) − Wα(1/3). Periodicity gives Vα(0) = Vα(1) = 0 and ensures the intended joins. The W curves and hybrids containing them use at least 32,769 plotting positions. Prediction loss uses random test X.
- Conditional diagnostics use the named half-domain regions linear and rough for linear to rough, and lower roughness and higher roughness for two local roughness regimes. The composite uses linear on [0, 0.34), step on [0.34, 0.67), and rough on [0.67, 1]. Right regions include x = 1.

## Regression procedures

1. Linear, quadratic, and cubic fits use least squares with an intercept and all centred powers (x − 0.5)¹ through the specified degree. The numerical solver is `numpy.linalg.lstsq(rcond=None)`.
2. The random forest uses scikit-learn `RandomForestRegressor` with `n_estimators=64`, `criterion="squared_error"`, `bootstrap=True`, `max_samples=None`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=3`, `min_weight_fraction_leaf=0.0`, `max_features=1.0`, `max_leaf_nodes=None`, `min_impurity_decrease=0.0`, `ccp_alpha=0.0`, `monotonic_cst=None`, `oob_score=False`, `warm_start=False`, `n_jobs=1`, `verbose=0` and the derived forest seed. Prediction averages all trees with the scikit-learn float32 input convention.
3. The kNN regressor uniformly averages the k nearest training responses in absolute x-distance, preferring the lower coordinate for distance ties. With m = n − ceil(n/5), its grid is the sorted unique values ceil(1.35ʲ) ≤ m for integers j ≥ 0, plus m.
4. Local linear regression fits an unweighted intercept and slope within a symmetric box window |training X − query x| ≤ h and predicts its intercept at the query. The radius expands as needed to include at least the six nearest training observations inclusive of distance ties. At the design boundary the fit uses the available one-sided observations. When the local design is rank deficient use the local response mean. Candidates are (0.5/n)·2^(j/2) < 2 for integers j ≥ 0, plus 2.
5. The kNN and local linear fits share shuffled five-fold scikit-learn KFold splits from one derived CV seed. Pool squared validation errors by observation across the five held-out sets. Choose the lowest pooled mean with exact ties going to the smaller grid value, then refit on all n training observations.
6. Isotonic regression uses increasing scikit-learn isotonic least squares with equal weights, linear interpolation between knots, and endpoint clipping outside the training range.
7. The natural cubic smoothing spline minimises Σᵢ(yᵢ − s(xᵢ))² + λ ∫ (s″(x))² dx. Select λ by minimising generalized cross-validation, (RSS/n)/(1 − tr(Sλ)/n)², on 10^(−12), 10^(−11.5), …, 10^(−1), and the linear limit λ = ∞. Exact ties go to the largest λ. Spline predictions extrapolate linearly beyond the boundary knots.
8. Both neural fits use input 2x − 1, a 24-unit fully connected ReLU hidden layer and scalar affine output. A seeded permutation assigns the first floor(0.8n) observations to training, with the remainder held out. Initialise hidden weights independently uniformly on [−√6, √6]. Set each hidden bias to the negative of its weight times an independent Uniform[−1,1] draw. Initialise output weights Uniform[−1/√24, 1/√24] and the output bias at zero. Seed splitting and initialisation draws come from the same dedicated PCG64 stream, in that order. Adam uses learning rate 0.01, β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸, zero weight decay, and a constant learning rate. Each epoch performs one full-batch update minimising training MSE. Both outputs come from a single deterministic 160-epoch trajectory recording training and validation MSE after each update. Fixed stopping uses epoch 160. For early stopping the first epoch anchors validation loss. A new loss strictly more than 0.0001 below the current anchor resets the patience count and moves the anchor. At the first 20 consecutive non-reset epochs, freeze eligibility at that epoch. If no such trigger occurs, every epoch remains eligible. Restore the earliest minimum validation MSE among eligible checkpoints.
9. The training mean is a diagnostic baseline reported alongside performance estimates. The first three polynomial degrees, four procedures from the forest through isotonic, spline, and two neural checkpoints form the ten primary competitors.

## Randomness, storage, and comparisons

The master seed is 20261207. Stream identities are fixed integers for training data, test data, cross-validation, forest, and neural trajectories. NumPy SeedSequence derives each stream from the master seed, configuration namespace (main 0, pilot 1, smoke 2), function's zero-based position in this protocol, n, 100σ, zero-based repetition, and stream identity. Data and neural streams use PCG64 with unsigned 64-bit child seeds. CV and forest use unsigned 32-bit child seeds for scikit-learn. For each dataset draw all X before drawing all errors. Save each child seed on every method row. The trained predictor receives only training data and method-specific seeds. Write deterministic resumable chunks. Store fit and prediction failures as rows with a status, detail, and missing loss. Report all failures and investigate their causes.

For each method and scenario report mean noisy test MSE, Monte Carlo standard error (sample standard deviation divided by √R), median, a marginal 95% Student-t interval for the mean, and empirical 2.5% and 97.5% loss quantiles. Use successful losses per method for these descriptive summaries, including the diagnostic baseline.

Use repetitions with valid paired losses for all ten primary methods in a scenario for the 45 primary method comparisons. For each pair form a two-sided Student-t interval for the mean of the paired loss differences, using Bonferroni level 1 − 0.05/45. A method beats another only if the entire interval for its mean difference is strictly below zero. Its feasible rank interval is [1 + number clearly better, 10 − number clearly worse]. Award a clear rank only if the interval is a singleton. The clear winner must also have the lowest numeric mean on common support. With no clear first place record “no clear winner.” With fewer than two complete primary repetitions leave all positions unresolved. This multiplicity control is within a scenario, with no cross-scenario claim.

Count clear placements and unresolved scenarios by method, n, σ, and broad family. Summarise excess mean MSE above the observed scenario minimum, both absolute and relative to that minimum, averaging across scenarios. In the family-balanced summary first average within family, then average those family summaries with equal family weights. Use the same primary methods and common support in each scenario. Regional losses are within-region means per repetition and serve a descriptive purpose.

For the neural analysis define the paired contrast as early minus fixed test MSE. Use the successful pair support, weight scenario means equally within each stratum, and combine their independent Monte Carlo variances. Report a two-sided ordinary 95% interval using a Satterthwaite degrees-of-freedom approximation and count the scenario wins certified by the primary simultaneous intervals. Summarise by n, σ, and family. Examine training and stopping metadata separately from these test comparisons.

Choose representative fits solely for display. Within each scenario use the primary method with the lowest full-precision numerical mean MSE on common support. Break exact ties by method order as listed. Use the successful repetition whose loss is nearest that method's median loss on common support, breaking exact ties by smallest repetition index. Regenerate the predictor from the saved seed. Show six superimposed truth and fit panels per function, with n, σ, method, and clear-winner status labelled. An unresolved panel explicitly identifies the lowest observed mean without claiming a clear winner.

## Report

Include an executive summary, data generation and methods, function gallery, one-page profiles for the 25 functions, clear placements and excess loss summaries, the family-balanced comparison, regional diagnostics, the dedicated paired neural stopping comparison, limitations, and reproduction details. Each profile presents the six representative panels, a table of mean test MSE with Monte Carlo SE, and a brief interpretation. Use the scientific results and figures from the committed raw data and locked build workflow.
