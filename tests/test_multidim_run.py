"""Check shared data, exact CPU scheduling replay and recoverable work units."""

import numpy as np

from regstudy.multidim_run import (
    Config, Job, RAW_NAME, _sample, jobs_for, read_config, read_rows, seeds_for, simulate, MAIN_CONFIG,
)


def test_complete_design_and_shared_seed_blocks():
    full = read_config(MAIN_CONFIG)
    assert sum(len(list(full.cases(d))) for d in full.dimensions) == 58
    assert len(jobs_for(full)) == 18 * full.repetitions
    low = seeds_for(full, Job(2, 100, 0.25, 7))
    high = seeds_for(full, Job(5, 100, 0.25, 7))
    assert [low[key] for key in ("train", "test")] == [high[key] for key in ("train", "test")]
    assert low["neural_fixed"] != high["neural_fixed"]
    x_low, noise_low = _sample(100, low["train"], 0.25)
    x_high, noise_high = _sample(100, high["train"], 0.25)
    np.testing.assert_array_equal(x_low[:, :2], x_high[:, :2])
    np.testing.assert_array_equal(noise_low, noise_high)
    assert low["train"] != low["test"]


def test_resume_rebuilds_and_matches_serial(tmp_path):
    config = Config(61, 9, ("linear",), (2,), (100,), (0.25,), 2, 256)
    serial = tmp_path / "serial"
    resumed = tmp_path / "resumed"
    assert simulate(config, serial)
    assert not simulate(config, resumed, max_jobs=1)
    checkpoint = next((resumed / "checkpoints").glob("*.csv.gz"))
    original_mtime = checkpoint.stat().st_mtime_ns
    assert simulate(config, resumed, workers=2)
    assert checkpoint.stat().st_mtime_ns == original_mtime
    assert (serial / RAW_NAME).read_bytes() == (resumed / RAW_NAME).read_bytes()
    rows = list(read_rows(resumed / RAW_NAME))
    assert len(rows) == 18 and all(row["status"] == "ok" for row in rows)
    assert all(row["left_n"] == "" for row in rows if row["layout"] == "fixed")
    assert all(sum(int(row[k]) for k in ("left_n", "right_n", "boundary_n")) == 256 for row in rows
               if row["layout"] != "fixed")
    checkpoint.write_bytes(b"corrupt gzip")
    assert simulate(config, resumed)
    assert (serial / RAW_NAME).read_bytes() == (resumed / RAW_NAME).read_bytes()
