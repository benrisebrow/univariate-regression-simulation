# Method study status

The protocol was committed as 24851d7 before the pilot. The preceding primary estimator implementations are unchanged. The full-data network is a separately stored sensitivity check.

The 33-second pilot completed all 112 settings twice, with 672 valid primary rows and 16 valid sensitivity rows. The saved audit verified the noisy and signal losses, nested data and shared seeds, eight exact primary replays and two exact sensitivity replays. Independent quadrature validated the population moments, and a separate dense Adam implementation checked the full-data diagnostic. Spline rotations matched the registered numerical tolerance.

The main four-worker run completed 800 work units in 21.5 minutes. All 112 settings have 100 repetitions, with 33,600 valid primary fits and 800 valid full-data network fits. The saved-seed audit reproduced eight primary cases and two sensitivity cases exactly. Resuming from all 800 checkpoints required zero fits and preserved the two compressed loss files and run manifest byte-for-byte.

Independent calculations reproduced all 336 simultaneous primary intervals and corresponding clear and practical decisions, 224 head-to-head intervals, 2,016 planned setting contrasts and their 1,008 aggregate intervals, and 48 sensitivity setting contrasts with 210 aggregate intervals. All 6,400 matched spline rotation pairs stayed within tolerance for both MSE outcomes. The largest discrepancy was 1.55 × 10⁻¹⁵ and the selected GCV grid point matched in every pair.

The working environment passed all 186 tests.

The 16-page figure-free PDF passed visual and structural review. All 112 setting identifiers and decisions, 1,344 printed numerical cells, and four links to prior studies were verified. The clean Git archive installed the locked environment, passed all 186 tests, and reproduced the saved audit JSON, all 17 derived CSVs and the PDF byte-for-byte. The publication branch is main.
