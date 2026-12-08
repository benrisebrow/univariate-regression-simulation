# Method study status

The protocol was committed as 24851d7 before the pilot. The preceding primary estimator implementations are unchanged. The full-data network is a separately stored sensitivity check.

The 33-second pilot completed all 112 settings twice, with 672 valid primary rows and 16 valid sensitivity rows. The saved audit verified the noisy and signal losses, nested data and shared seeds, eight exact primary replays and two exact sensitivity replays. Independent quadrature validated the population moments, and a separate dense Adam implementation checked the full-data diagnostic. Spline rotations matched the registered numerical tolerance.

The main four-worker run is processing 800 work units and will use 100 repetitions per setting. Planned inference, the PDF, independent audits and remote verification follow.
