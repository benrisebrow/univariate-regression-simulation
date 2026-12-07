# Multidimensional study status

Protocol registered in commit 3696a07 before numerical results were analysed. The operational pilot used independent seeds and ran all three dimensions, six sample-size and noise combinations, three shapes, and the two-response-coordinate Weierstrass cases. It covered 174 settings with two repetitions and 1,044 successful method rows. Eight paired pilot cases replayed exactly.

The pilot completed in 37.3 wall seconds on this environment's four-vCPU quota. The nine size-by-dimension cell timings, weighted by the actual core design's setting counts, estimated 52.0 minutes for 100 repetitions and 103.9 minutes for 200, before final auditing and report generation. A GPU was unavailable. Optimisations already in use included reusing the spline decomposition and test basis within blocks, specialised compiled binary64 neural kernels, and an exactly inverted spatial query permutation for forest prediction. The 200-repetition target exceeded the practical execution budget on this instance. The registered fallback of 100 equal repetitions was selected using the timing measurements before analysing any main losses. All 348 settings, all 20,000 test draws, and both fixed estimator budgets are retained.

The full run is checkpointing 1,800 work units with four workers. Final analysis, PDF, audit and GitHub verification follow.
