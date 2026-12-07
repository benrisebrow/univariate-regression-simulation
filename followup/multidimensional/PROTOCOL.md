# Protocol for the multidimensional regression study

Compare a joint thin-plate regression spline, the original fixed random forest, and the expanded fixed standard neural network. The three outcomes of interest are the cost of padding a signal with independent noise coordinates, the cost of switching which response coordinates matter, and the localisation of the switching cost near the region boundary versus the interiors. This specification was set before seeing any results for the multidimensional fits.

## Data and signals

Use d ∈ {2, 3, 5}, n ∈ {100, 500, 2000}, σ ∈ {0.25, 1.0}, X drawn from the uniform product distribution on the unit cube, and Y = f(X) + independent N(0, σ²) noise. In each repetition all methods use the same training and independent 20,000-observation test draws. Keep the original univariate results and the neural budget follow-up intact.

Use the original unit-variance curves for linear, sigmoid, high-frequency sine, Donoho–Johnstone Blocks, sharp cusp and the finite Weierstrass approximation at α = 0.50, with their exact definitions in the parent protocol. Write h for the corresponding standardised one-dimensional curve. Write a(t) = min(1, 20 abs(t − 0.5)), with left and right defined by X₁ < 0.5 and X₁ ≥ 0.5.

| Layout | Dimensions | Raw left signal | Raw right signal |
|---|---|---|---|
| Fixed | 2, 3, 5 | h(X₂) | h(X₂) |
| Stable | 2, 3, 5 | a(X₁) h(X₂) | −a(X₁) h(X₂) |
| Switching | 3, 5 | a(X₁) h(X₂) | −a(X₁) h(X₃) |
| Switching | 2 | a(X₁) h(X₂) | −a(X₁) h(2X₁ − 1) |
| Stable two | 5, sigmoid and Weierstrass | a(X₁)[h(X₂)+h(X₃)]/√2 | −a(X₁)[h(X₂)+h(X₃)]/√2 |
| Switching two | 5, sigmoid and Weierstrass | a(X₁)[h(X₂)+h(X₃)]/√2 | −a(X₁)[h(X₄)+h(X₅)]/√2 |

The fixed signal has centre 0 and scale 1. Both stable designs, switching in d = 3 or 5, and switching two have centre 0 and variance 14/15. The taper is independent of the unit-variance branch responses in these designs. For switching in two dimensions let w(u) = min(1, 10u). Its raw mean is −½∫₀¹w(u)h(u)du and its second moment is 7/15 + ½∫₀¹w(u)²h(u)²du. Compute these integrals on breaks at 0.1 and the original curve's known irregularities, with QUADPACK absolute and relative tolerances of 10⁻¹². Use composite 8-point Gauss–Legendre quadrature with 16,384 equal subintervals augmented by the known breaks for the oscillatory Weierstrass curve. Subtract the corresponding mean and divide by the population standard deviation. Constants stay identical under exact padding.

There are 58 shape-layout-dimension combinations across six sample size and noise settings, for 348 principal settings. Target 200 repetitions. If the measured pilot and reasonable optimisation show the target is infeasible with the available resources, run at least 100 repetitions at every setting and document the resource decision using timings alone before analysing main losses.

## Seeds and measured losses

Use master seed 20261207 and namespace 3 for the main experiment. The separate pilot uses namespace 4. NumPy SeedSequence keys for train and test streams are (master seed, namespace, n, 100σ, zero-based repetition, stream), with stream identifiers 0 and 1. Derive unsigned 64-bit seeds and initialise PCG64. Draw all five columns of uniform covariates, then all Gaussian errors from each stream. Within each (n, σ, repetition) block every shape, layout and dimension shares these data, using the first d columns and the same realised noise. This includes both signal controls and switching comparisons. Streams 2, 3 and 4 encode spline, random forest and neural method seeds, with dimension appended to the key. Use uint32 for the forest's seed and uint64 for the neural seed. The spline is deterministic and stores its unused seed for a uniform schema. Method seeds are shared across shapes and layouts at the same block and dimension.

The primary loss is the mean of (Y_test − predicted Y)². For each two-region layout record regional means and test counts for X₁ < 0.45, X₁ ∈ [0.45, 0.55], and X₁ > 0.55. The respective population shares are 0.45, 0.10, and 0.45. The pooled interior uses the count-weighted mean of the two interiors. Scoring uses the original noisy observations throughout.

## Three methods

**Joint thin-plate regression spline.** Use orders m = 2, 2, 3 in dimensions d = 2, 3, 5 and basis limits min(n, k) with k = 36, 48, 72. Select distinct centres from the training covariates by deterministic greedy farthest-point Euclidean selection starting at the point closest to the cube centre, with input-row order breaking ties. Include the polynomial null space of degree less than m using rescaled 2X − 1 coordinates. On raw-coordinate Euclidean distances use r² log r in d = 2 and −r in d = 3 and d = 5, with zero value at r = 0. Project radial coefficients onto the subspace satisfying the polynomial moment constraints at the centres. Use generalised cross-validation with the exact trace from the singular spectrum of the polynomial-residualised, penalty-whitened training design. The grid is 0, s_max² times 10^j for j = −12, −11.5, …, 4, and the polynomial limit λ = ∞. The scale s_max² is the largest squared singular value. Use the largest λ in exact ties. Store λ, GCV, effective degrees of freedom, and basis limit, and flag EDF ≥ 90% of the limit. Covariate-only training decompositions and held-out evaluation bases may be cached separately for repeated signals. The held-out basis contributes only to predictions.

**Fixed random forest.** Reuse every setting in the univariate protocol and the original FOREST_SETTINGS. This means 64 bootstrap CART trees, squared-error splitting, all features available at each split, and minimum terminal leaf size of three. Fit on all training observations with the derived forest seed and one inner worker. Predict the equally weighted mean of the same trees under the scikit-learn float32 covariate split convention.

**Fixed standard network.** Use all d rescaled inputs, one 128-unit ReLU hidden layer and a scalar affine output. Use 1,600 full-batch Adam updates with learning rate 0.01, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸, and no decay or schedule. Use binary64 arithmetic. A seeded PCG64 generator first permutes the training rows, with the first floor(0.8n) used for optimisation and the rest reserved for validation diagnostics. Draw a row-major (128,d) array of hidden weights independently Uniform[−√(6/d),√(6/d)]. Draw an independent array U of that shape uniformly on [−1,1] and set each hidden bias to the negative dot product of the corresponding weight and U rows. Draw output weights Uniform[−1/√128,1/√128] and use output bias zero. This is the fan-in continuation of the original initialisation, with the initial ReLU hyperplanes passing through sampled cube points. Train on mean squared error and predict from update 1,600. Report training and validation measurements for diagnostics. The validation outcomes do not choose the checkpoint.

## Comparisons and uncertainty

Report mean, median and Monte Carlo SE for each model and setting, including the spread and extreme losses as diagnostics. Inspect unusually high errors and retain all valid outcomes. Flag test MSE ≥ 10 with its complete setting and seeds.

For each setting form two-sided Bonferroni-adjusted paired Student-t intervals for the three method pairs with family confidence 95%, using common complete support for the three primary methods. Report a clear winner when the minimum observed mean has its interval strictly below both competitors. Certify a specific later rank when its best and worst simultaneous supported rank coincide. Keep unresolved placements explicit. Report winners, margins, and rank summaries overall and by setting factors.

The planned secondary effects are fixed-padding differences 2→3 and 2→5, switching-padding difference 3→5, switching minus stable at d = 3 and 5, the separately labelled d = 2 routing-response case, and the two-coordinate five-dimensional comparison. For switching, report the signed cost per method and differences of these costs for each method pair. Calculate effects for total and, where available, left, right, boundary and pooled-interior test losses. Report boundary switching cost minus pooled-interior switching cost to distinguish localisation. The per-setting secondary intervals are nominal descriptive paired 95% intervals. They do not award primary ranks.

For aggregates of secondary contrasts, average setting-level paired differences within each (n, σ, repetition) block using repetitions complete for the constituent effects. Combine the means of independent (n, σ) blocks with weights proportional to their constituent setting counts, so settings have equal weight. Estimate each block's variance across its paired repetitions, add independent weighted variances, and use a two-sided Welch–Satterthwaite 95% interval. Report support and omitted blocks. Summarise overall and by n, σ, and shape, with design labels kept separate.

## Pilot, storage, and report

Use a two-repetition pilot with linear, Blocks and Weierstrass signals at every sample size, noise level and dimension. This includes the five-dimensional two-response-coordinate designs. Validate complete coverage, normalisation, equality under padding, paired data, active-coordinate roles, numerical calculations, failures, and exact saved-seed replay. Benchmark the unchanged scientific procedures on the available hardware. Commit the measured resource decision before main analysis.

Save atomic work units keyed by n, σ, d and repetition. A unit holds all corresponding signal layouts and all three methods. Audit the scientific inputs, stored losses and seeds. Rebuild all analysis tables from the raw file. The report uses prose and tables and covers all 348 settings, planned contrasts, regional errors, limitations, and reproduction. Commit the source, tests, lockfile, protocol, final raw results, aggregate tables, and PDF.
