# Study status

| Stage | Status |
|---|---|
| Repository and protocol | Frozen in commit d2cd0d2 before the main run |
| Implementation and gallery | All 25 functions, ten competitors, diagnostic mean, and independent data streams implemented and documented |
| Automated validation | 57 tests passed before the first pilot. The final suite has 64 passing tests, including five high-precision close-knot spline cases |
| Pilot | Both implementations covered 30 scenarios, 60 paired repetitions, and 660 method rows with zero failures. Eight saved-seed replays matched all stored fields in each pilot |
| Main simulation | Complete. All 3,000 checkpoint batches, 150 scenarios, 200 paired repetitions per scenario, and 330,000 method rows present. The final raw results have zero failures |
| Analysis | Complete. Independently recalculated all 6,750 paired simultaneous intervals, all ranks and 150 representative fitting decisions, regional totals, and the stratified and neural comparisons |
| Report and final rebuild | Complete. The 32-page main report and 25-page figure book passed visual and structural checks |
| GitHub | Publication branch main contains the protocol, source, results, and PDFs |

The initial main pass took 742 seconds on four workers plus consolidation. A near-coincident training pair revealed cancellation in the spline GCV trace calculation. The numerical replacement reran all 30,000 spline rows using the original seed streams in 125 seconds plus consolidation. The four original failures and one changed grid choice among previously finite fits are documented in `results/run_manifest.json`. All 300,000 other rows remained identical. The scientific protocol, estimator, and tuning grid stayed fixed.

The final raw audit found no missing or duplicate keys, nonfinite losses, or failures. Every saved field matched in eight randomly selected replayed repetitions. The smoke workflow and interrupted/resumed serial-equivalence validation passed.

A clean Git archive installed the lockfile and passed all 64 tests and the nine-page smoke workflow. All 13 summary CSVs and all three PDFs rebuilt byte-for-byte. The final checkpoint resume found all 3,000 batches complete and reproduced the raw-file SHA-256 without fitting any models. The report audit checked all 150 fit panels and 1,650 profile cells for numerically correct contents, labels, alignment, and print margins. An independent SciPy calculation also reproduced the ten most extreme spline losses and their GCV selections. Their magnitude is part of the small-sample result.
