"""Ensure the expanded replay preserves original pairing and checkpoint semantics."""

from dataclasses import replace

from threadpoolctl import threadpool_limits

from regstudy import neural_budget_run as budget
from regstudy.simulate import RAW_NAME, _write_rows, run_repetition
from regstudy.types import NEURAL_METHODS


def test_replay_preserves_original_rows_and_resumes(tmp_path, monkeypatch):
    config = replace(
        budget.study_config(), functions=("linear",), sample_sizes=(100,), noise_levels=(0.25,),
        repetitions=2, test_size=120, batch_size=1,
    )
    baseline = tmp_path / "original.csv.gz"
    with threadpool_limits(limits=1):
        _write_rows(baseline, (row for repetition in range(2)
                              for row in run_repetition(config, config.scenarios[0], repetition)))
    monkeypatch.setattr(budget, "BASELINE_HASH", budget._sha256(baseline))

    resumed = tmp_path / "resumed"
    assert not budget.simulate(config, resumed, baseline, max_batches=1)
    first = next((resumed / "checkpoints").glob("*.csv.gz"))
    modified = first.stat().st_mtime_ns
    assert budget.simulate(config, resumed, baseline, workers=2)
    assert first.stat().st_mtime_ns == modified

    serial = tmp_path / "serial"
    assert budget.simulate(config, serial, baseline)
    for filename in (RAW_NAME, budget.DIAGNOSTIC_NAME):
        assert (resumed / filename).read_bytes() == (serial / filename).read_bytes()

    old = [row for row in budget.read_rows(baseline) if row["method"] not in NEURAL_METHODS]
    new = [row for row in budget.read_rows(resumed / RAW_NAME) if row["method"] not in NEURAL_METHODS]
    assert new == old

    first.write_bytes(b"invalid gzip")
    assert budget.simulate(config, resumed, baseline)
    assert (resumed / RAW_NAME).read_bytes() == (serial / RAW_NAME).read_bytes()
    budget.audit(config, resumed, baseline)
