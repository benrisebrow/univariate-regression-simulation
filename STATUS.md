# Study status

| Stage | Status |
|---|---|
| Repository and protocol | Frozen in commit d2cd0d2 before the main run |
| Implementation and gallery | All 25 functions, ten competitors, diagnostic mean, and independent data streams implemented and documented |
| Automated validation | 57 tests passed before the first pilot. The final suite has 64 passing tests, including five high-precision close-knot spline cases |
| Pilot | Both implementations covered 30 scenarios, 60 paired repetitions, and 660 method rows with zero failures. Eight saved-seed replays matched all stored fields in each pilot |
| Main simulation | Complete. All 3,000 checkpoint batches, 150 scenarios, 200 paired repetitions per scenario, and 330,000 method rows present. The final raw results have zero failures |
| Analysis | Complete. Independently recalculated all 6,750 paired simultaneous intervals, all ranks and 150 representative fitting decisions, regional totals, and the stratified and neural comparisons |
| Report and final rebuild | Final layout inspection and clean-archive rebuild in progress |
| GitHub | Final push pending the report audit |

The initial main pass took 742 seconds on four workers plus consolidation. A near-coincident training pair revealed cancellation in the spline GCV trace calculation. The numerical replacement reran all 30,000 spline rows using the original seed streams in 125 seconds plus consolidation. The four original failures and one changed grid choice among previously finite fits are documented in `results/run_manifest.json`. All 300,000 other rows remained identical. The scientific protocol, estimator, and tuning grid stayed fixed.

The final raw audit found no missing or duplicate keys, nonfinite losses, or failures. Every saved field matched in eight randomly selected replayed repetitions. The smoke workflow and interrupted/resumed serial-equivalence validation passed.
