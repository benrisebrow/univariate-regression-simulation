# Follow-up status

The protocol was committed as 9e37bfc before any follow-up runs. Implementation and replay tests were committed as 8fd2f2e.

The pilot covered 30 settings and 60 paired repetitions. All 660 primary and baseline rows and 120 diagnostic rows were valid. The audit verified all copied classical and mean rows, all original narrow checkpoint losses, and eight exact saved-seed replays. Serial and parallel runs produced identical gzip files in automated tests, including resume and recovery of a corrupt checkpoint. No scientific settings changed after registration. A wording correction records that 160 updates of patience are eight times 20. The numeric settings in the registered protocol and implementation were already 160 and 20.

The full run completed all 3,000 checkpoint batches on four workers in 306 seconds before consolidation. All 30,000 paired repetitions passed the audit, with 330,000 primary and baseline rows, 60,000 diagnostics, and no fit failures. All 270,000 classical and baseline rows were identical to the original archive. The original narrow training and validation losses at epoch 160 matched exactly for all 30,000 repetitions. Eight expanded repetitions replayed exactly.

Independent calculations reproduced all 6,750 primary pairwise intervals, 2,100 additional planned comparisons, rankings, regional means, training-path summaries and 150 representative selections. The eight-page focused report, 32-page repeat report, and 25-page curve book passed visual and structural checks. The repeat report contains 150 fitted-curve panels and 1,650 method/scenario table entries.

A clean archive installed the locked environment and passed all 74 tests. Its audit JSON, all follow-up CSV tables, and all three follow-up PDFs rebuilt byte-for-byte. Both original report PDFs also rebuilt byte-for-byte with the shared reporting code. A main resume detected all 3,000 valid checkpoints, refitted zero models, and reproduced both raw gzip archives exactly. The publication branch is main.
