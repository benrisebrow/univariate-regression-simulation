"""Confirm literal response pairing and deterministic resume."""

import numpy as np

from regstudy import oblique_run as runner


def test_registered_design_and_pairing(monkeypatch):
    config = runner.read_config(runner.MAIN_CONFIG)
    jobs = runner.jobs_for(config)
    assert len(jobs) == 1400
    assert sum(len(runner.cases_for(config, job)) for job in jobs) == 9600
    pairs = iter((0, 1))
    shown = {}
    saved = {}

    def prepare(x, query, seeds):
        number = next(pairs)
        shown[number] = x, query, seeds
        return tuple(lambda: (None, number) for _ in runner.METHODS)

    def score(fit, query, train, test, masks):
        saved.setdefault(query, []).append((train, test))
        return "ok", "", 0.25, {}, {}

    monkeypatch.setattr(runner, "_preparations", prepare)
    monkeypatch.setattr(runner, "_score", score)
    rows, _ = runner._work(config, jobs[0], (("kink", "aligned"), ("kink", "oblique")))
    assert len(rows) == 6
    assert len({row["train_seed"] for row in rows}) == len({row["test_seed"] for row in rows}) == 1
    assert shown[0][2] == shown[1][2]
    for old, new in zip(saved[0], saved[1], strict=True):
        assert old[0] is new[0] and old[1] is new[1]
    rotation = runner.householder(jobs[0].d)
    np.testing.assert_allclose((2*shown[0][0]-1) @ rotation, 2*shown[1][0]-1, atol=1e-14)
    np.testing.assert_allclose((2*shown[0][1]-1) @ rotation, 2*shown[1][1]-1, atol=1e-14)


def test_resume_is_exact(tmp_path):
    config = runner.Config(4, 20261207, (2,), (100,), None, (0.25,), 2, 256)
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    assert runner.simulate(config, serial)
    assert not runner.simulate(config, parallel, max_jobs=1)
    checkpoint = next((parallel/"checkpoints").glob("*.csv.gz"))
    written = checkpoint.stat().st_mtime_ns
    assert runner.simulate(config, parallel, workers=2)
    assert checkpoint.stat().st_mtime_ns == written
    output = parallel / runner.RAW_NAME
    assert output.read_bytes() == (serial/runner.RAW_NAME).read_bytes()
    assert all(row["status"] == "ok" for row in runner.read_rows(output))
    checkpoint.write_bytes(b"invalid data")
    assert runner.simulate(config, parallel)
    assert output.read_bytes() == (serial/runner.RAW_NAME).read_bytes()
