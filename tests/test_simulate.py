"""Audit pairing, stream separation, and deterministic checkpoints."""

from dataclasses import replace

import numpy as np

from regstudy import simulate
from regstudy.design import derive_seeds, generate_data, load_config
from regstudy.types import Fit, METHODS


def test_training_only_fit_and_common_noisy_test_arrays(monkeypatch):
    config = replace(load_config(), test_size=17)
    scenario = config.scenarios[0]
    seeds = derive_seeds(config, scenario, 1)
    training, test = generate_data(config, scenario, seeds)
    recorded = []

    def training_only(x, y, fit_seeds):
        np.testing.assert_array_equal(x, training[0])
        np.testing.assert_array_equal(y, training[1])
        assert fit_seeds == seeds
        assert not x.flags.writeable and not y.flags.writeable

        def predict(query):
            np.testing.assert_array_equal(query, test[0])
            assert not query.flags.writeable
            recorded.append(query)
            return np.zeros_like(query)

        return {method: Fit(predict) for method in METHODS}

    monkeypatch.setattr(simulate, "fit_predictors", training_only)
    rows = simulate.run_repetition(config, scenario, 1)
    assert len(rows) == len(METHODS) == len(recorded)
    assert all(query is recorded[0] for query in recorded)
    assert {row["test_mse"] for row in rows} == {float(np.square(test[1]).mean())}
    assert len(set(seeds.values())) == len(seeds)
    assert derive_seeds(config, scenario, 2)["train"] != seeds["train"]
    assert derive_seeds(replace(config, namespace=1), scenario, 1)["train"] != seeds["train"]


def test_parallel_resume_matches_serial(tmp_path):
    config = replace(load_config(), functions=("linear",), sample_sizes=(100,), noise_levels=(0.25,),
                     repetitions=2, test_size=128, batch_size=1)
    serial = simulate.simulate(config, tmp_path / "serial")
    resumed = tmp_path / "resumed"
    assert simulate.simulate(config, resumed, max_batches=1) is None
    first_checkpoint = next((resumed / "checkpoints").glob("*.csv.gz"))
    before = first_checkpoint.stat().st_mtime_ns
    result = simulate.simulate(config, resumed, workers=2)
    assert first_checkpoint.stat().st_mtime_ns == before
    assert serial.read_bytes() == result.read_bytes()
    assert all(row["status"] == "ok" for row in simulate.read_rows(result))

    first_checkpoint.write_bytes(b"invalid gzip")
    result = simulate.simulate(config, resumed)
    assert serial.read_bytes() == result.read_bytes()


def test_invalid_predictions_are_recorded(monkeypatch):
    config = replace(load_config(), test_size=17)
    monkeypatch.setattr(simulate, "fit_predictors", lambda x, y, seeds: {
        "linear": Fit(lambda query: np.full_like(query, np.nan)),
        "cubic": Fit(None, status="fit_error", detail="example fit failure"),
    })
    rows = simulate.run_repetition(config, config.scenarios[0], 0)
    assert [row["status"] for row in rows] == ["predict_error", "fit_error"]
    assert all(row["test_mse"] is None and row["detail"] for row in rows)
