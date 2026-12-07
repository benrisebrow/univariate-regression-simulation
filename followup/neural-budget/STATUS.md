# Follow-up status

The protocol was committed as 9e37bfc before any follow-up runs. Implementation and replay tests were committed as 8fd2f2e.

The pilot covered 30 settings and 60 paired repetitions. All 660 primary and baseline rows and 120 diagnostic rows were valid. The audit verified all copied classical and mean rows, all original narrow checkpoint losses, and eight exact saved-seed replays. Serial and parallel runs produced identical gzip files in automated tests, including resume and recovery of a corrupt checkpoint. No changes to the protocol followed the pilot.

The full run is processing 3,000 checkpoint batches on four workers, with all 200 original repetitions per setting. Final analysis, report rendering, clean-environment verification, and GitHub publication are pending.
