"""Validate the registered pairing and checkpoint workflow."""

import numpy as np

from regstudy import regime_run as runner


def test_registered_sizes_and_nested_samples():
    config = runner.read_config(runner.MAIN_CONFIG)
    jobs = runner.jobs_for(config)
    assert len(jobs) == 800 and len(runner.CASES) == 14
    assert sum(runner.is_sentinel(job, *case) for job in jobs for case in runner.CASES) == 800
    small = runner.Job(5, 500, 0.25, 21)
    large = runner.Job(5, 2000, 1.0, 21)
    lower = runner.seeds_for(config, small)
    upper = runner.seeds_for(config, large)
    assert lower["train"] == upper["train"] and lower["test"] == upper["test"]
    assert lower["neural_fixed"] != upper["neural_fixed"]
    same_size = runner.seeds_for(config, runner.Job(5, 2000, 0.25, 21))
    assert same_size == upper and upper["neural_fixed"] == upper["neural_full"]
    x, noise, test, test_noise = runner._paired_data(config, small, lower)
    large_x, large_noise, large_test, large_test_noise = runner._paired_data(config, large, upper)
    np.testing.assert_array_equal(x, large_x[:500])
    np.testing.assert_array_equal(noise, large_noise[:500])
    np.testing.assert_array_equal(test, large_test)
    np.testing.assert_array_equal(test_noise, large_test_noise)


def test_rotation_reuses_actual_response_arrays(monkeypatch):
    config = runner.Config(8, 20261207, (2,), (100,), (0.25,), 1, 128)
    saved = {}
    next_position = iter(range(3))

    def prepare(x, query, seeds):
        number = next(next_position)
        return tuple(lambda: (None, number) for _ in runner.METHODS)

    def score(fit, query, *responses):
        saved.setdefault(query, []).append(responses)
        return "ok", "", 0.5, 0.25, {}

    monkeypatch.setattr(runner, "_preparations", prepare)
    monkeypatch.setattr(runner, "_score", score)
    cases = tuple(case for case in runner.CASES if case[0] == "smooth_transition")
    rows, _ = runner._work(config, runner.jobs_for(config)[0], cases)
    assert len(rows) == 9
    for second, third in zip(saved[1], saved[2], strict=True):
        assert all(a is b for a, b in zip(second, saved[0][0], strict=True))
        assert all(a is b for a, b in zip(third, saved[0][0], strict=True))


def test_atomic_resume_rebuilds_both_archives(tmp_path):
    config = runner.Config(8, 20261207, (2,), (100,), (0.25,), 2, 128)
    first, resumed = tmp_path / "serial", tmp_path / "resumed"
    assert runner.simulate(config, first)
    assert not runner.simulate(config, resumed, max_jobs=1)
    checkpoint = next((resumed / "checkpoints").glob("*.csv.gz"))
    changed_at = checkpoint.stat().st_mtime_ns
    assert runner.simulate(config, resumed, workers=2)
    assert checkpoint.stat().st_mtime_ns == changed_at
    for name in (runner.RAW_NAME, runner.SENSITIVITY_NAME):
        assert (first / name).read_bytes() == (resumed / name).read_bytes()
    assert all(row["status"] == "ok" for row in runner.read_rows(resumed / runner.RAW_NAME))
    checkpoint.write_bytes(b"bad checkpoint")
    assert runner.simulate(config, resumed)
    assert (first / runner.RAW_NAME).read_bytes() == (resumed / runner.RAW_NAME).read_bytes()
