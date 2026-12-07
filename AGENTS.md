# Regression study

Use the locked environment with `uv sync --locked`. Run the tests with `uv run --locked pytest`. The README gives the smoke, main, analysis, figure, report, and audit commands.

Treat PROTOCOL.md as the pre-run scientific specification. Record genuine implementation corrections and the affected outputs in CHANGELOG.md. Record new validation and run milestones in STATUS.md. Preserve test-data isolation during fitting and preserve paired test observations across methods. Never use pilot or main losses for hyperparameter changes.

Keep numerical result artifacts and the final PDF under version control. Simulation checkpoints, environments, and pilot and smoke outputs are ignored.
