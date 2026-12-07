# Oblique-signal study status

The protocol was committed as 525d76b before any pilot results. The three original multidimensional estimators are unchanged.

The 33.0-second pilot completed all 96 settings twice with zero failures. Eight selected cases replayed exactly. An independent audit matched all 288 primary intervals and the rotation and head-to-head analyses. The spline's maximum paired rotation MSE discrepancy was 1.11 × 10⁻¹⁵ over 84 pairs. An independent dense Adam implementation also verified fixed training at n = 4,000 and d = 5. The pilot did not change the scientific settings.

The full experiment completed 1,400 independent data blocks on four CPUs in 21.8 minutes. The final audit verified all 96 settings, 100 repetitions per setting, 28,800 valid method rows, and eight exact saved-seed replays. All 4,200 spline rotation pairs stayed within tolerance, with a maximum MSE discrepancy of 4.44 × 10⁻¹⁵ and no changes to the selected scaled λ grid point.

At the midpoint health check, 742 blocks and 15,267 method rows were complete, with status counts {'ok': 15267}. All 161 tests passed.

Independent calculations reproduced the 288 simultaneous primary intervals, clear ranks and stratified counts, 252 rotation contrasts, and 192 neural head-to-head contrasts, including their shared-block aggregate intervals. The ten-page text-and-table PDF passed visual inspection. All 96 setting keys and 864 performance values matched the CSVs, and every displayed outcome matched its certified decision. The final clean rebuild and push are in progress.
