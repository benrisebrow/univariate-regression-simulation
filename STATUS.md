# Study status

| Stage | Status |
|---|---|
| Repository and protocol | Frozen in commit d2cd0d2 before the main run |
| Implementation and gallery | All 25 functions, ten competitors, mean baseline, and independent data streams implemented |
| Automated validation | 57 tests passed in the locked environment before the pilot |
| Pilot | 30 scenarios, 60 paired repetitions, 660 method rows, and zero failures. Eight saved-seed replays matched every stored field |
| Main simulation | Starting 3,000 atomic batches on four workers, with 200 repetitions per scenario |
| Analysis and report | Statistical pipeline validated on a synthetic full-size fixture. PDF integration and layout checks under way |
| Final audit and GitHub push | Pending |

The execution workspace has a four-vCPU quota and 16 GiB memory. The validated pilot completed simulation and checkpointing in 3.5 seconds, including first-batch startup. A warm one-core numerical benchmark put the estimated main compute time near ten minutes with four workers. The smoke study also completed with two workers, and the automated interrupted/resumed run produced a byte-identical raw CSV to the serial run. The pilot served as a correctness and operational check. No scientific hyperparameters changed and no protocol deviations were required.
