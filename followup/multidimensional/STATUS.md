# Multidimensional study status

Protocol registered in commit 3696a07 before numerical results were analysed. The operational pilot used independent seeds and ran all three dimensions, six sample-size and noise combinations, three shapes, and the two-response-coordinate Weierstrass cases. It covered 174 settings with two repetitions and 1,044 successful method rows. Eight paired pilot cases replayed exactly.

The pilot completed in 37.3 wall seconds on this environment's four-vCPU quota. The nine size-by-dimension cell timings, weighted by the actual core design's setting counts, estimated 52.0 minutes for 100 repetitions and 103.9 minutes for 200, before final auditing and report generation. A GPU was unavailable. Optimisations already in use included reusing the spline decomposition and test basis within blocks, specialised compiled binary64 neural kernels, and an exactly inverted spatial query permutation for forest prediction. The 200-repetition target exceeded the practical execution budget on this instance. The registered fallback of 100 equal repetitions was selected using the timing measurements before analysing any main losses. All 348 settings, all 20,000 test draws, and both fixed estimator budgets are retained.

The main run completed all 1,800 work units in 48.0 minutes on four workers. The final audit verified 348 settings at 100 repetitions, 600 shared data blocks, and 104,400 successful method rows. All eight selected cases replayed exactly. Independent calculations reproduced all 1,044 simultaneous primary intervals and all 4,644 setting-level contrasts, along with the covariance-aware aggregate intervals.

At the first quarter review, 479 work units and 27,774 method rows had checkpointed. Status counts were {'ok': 27774}. The locked test suite passed all 135 tests.

At the midpoint review, 950 work units and 55,092 method rows had checkpointed. Status counts were {'ok': 55092}.

The final 19-page PDF uses prose and tables only. The visual and structural audit found no missing labels, clipped text or images, and all 3,132 printed performance values reconcile with the CSVs. Final clean-archive and remote verification are in progress.
