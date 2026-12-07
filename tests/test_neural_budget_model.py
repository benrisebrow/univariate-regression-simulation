import numpy as np
import numpy.testing as npt

from regstudy.neural import MIN_IMPROVEMENT, fit_neural, train_neural
from regstudy.neural_budget_model import (
    LONG_EPOCH,
    NARROW_WIDTH,
    PATIENCE,
    SHORT_EPOCH,
    WIDE_WIDTH,
    _checkpoint_epochs,
    _predict_segments,
    _segments,
    fit_budget_neural,
    train_budget_trajectory,
)


def _sample():
    rng = np.random.default_rng(41)
    x = rng.uniform(size=137)
    y = np.sin(6 * np.pi * x) + 0.25 * rng.normal(size=x.size)
    return x, y


def test_narrow_long_prefix_exactly_matches_original_network():
    x, y = _sample()
    original = train_neural(x, y, neural_seed=93)
    extended = train_budget_trajectory(
        x, y, neural_seed=93, width=NARROW_WIDTH, epochs=LONG_EPOCH
    )
    npt.assert_array_equal(extended.training_indices, original.training_indices)
    npt.assert_array_equal(extended.validation_indices, original.validation_indices)
    npt.assert_array_equal(extended.parameters[:SHORT_EPOCH], original.parameters)
    npt.assert_array_equal(extended.training_mse[:SHORT_EPOCH], original.training_mse)
    npt.assert_array_equal(extended.validation_mse[:SHORT_EPOCH], original.validation_mse)
    grid = np.linspace(0.0, 1.0, 302)
    original_fit = fit_neural(x, y, neural_seed=93)["neural_fixed"]
    segments = _segments(extended.parameters[SHORT_EPOCH - 1], NARROW_WIDTH)
    npt.assert_array_equal(_predict_segments(2 * grid - 1, *segments), original_fit.predict(grid))


def test_both_widths_share_the_split_and_wide_fit_excludes_validation_targets():
    x, y = _sample()
    narrow = train_budget_trajectory(x, y, neural_seed=93, width=NARROW_WIDTH, epochs=SHORT_EPOCH)
    wide = train_budget_trajectory(x, y, neural_seed=93, width=WIDE_WIDTH, epochs=SHORT_EPOCH)
    npt.assert_array_equal(wide.training_indices, narrow.training_indices)
    npt.assert_array_equal(wide.validation_indices, narrow.validation_indices)
    edited = y.copy()
    edited[wide.validation_indices] += 10
    repeated = train_budget_trajectory(x, edited, neural_seed=93, width=WIDE_WIDTH, epochs=SHORT_EPOCH)
    npt.assert_array_equal(repeated.parameters, wide.parameters)
    npt.assert_array_equal(repeated.training_mse, wide.training_mse)
    assert not np.array_equal(repeated.validation_mse, wide.validation_mse)


def test_wide_checkpoint_selection_and_independent_short_replay():
    x, y = _sample()
    fits = fit_budget_neural(x, y, neural_seed=93)
    trajectory = train_budget_trajectory(x, y, neural_seed=93, width=WIDE_WIDTH, epochs=LONG_EPOCH)
    early, trigger = _checkpoint_epochs(trajectory.validation_mse)
    standalone_short = fit_budget_neural(x, y, neural_seed=93, method_names=["wide_short"])["wide_short"]
    grid = np.linspace(0.0, 1.0, 303)
    for method, epoch in (("neural_early", early), ("wide_short", SHORT_EPOCH), ("neural_fixed", LONG_EPOCH)):
        fit = fits[method]
        assert fit.status == "ok"
        assert fit.tuning["width"] == WIDE_WIDTH
        assert fit.tuning["epoch"] == epoch
        assert set(fit.tuning["checkpoint_validation_mse"]) == {"160", "400", "800", "1600"}
        prediction = fit.predict(grid)
        assert np.isfinite(prediction).all()
        segments = _segments(trajectory.parameters[epoch - 1], WIDE_WIDTH)
        npt.assert_array_equal(prediction, _predict_segments(2 * grid - 1, *segments))
    assert fits["neural_early"].tuning["patience_trigger_epoch"] == trigger
    assert fits["narrow_long"].tuning["width"] == NARROW_WIDTH
    assert fits["narrow_long"].tuning["epoch"] == LONG_EPOCH
    npt.assert_array_equal(fits["wide_short"].predict(grid), standalone_short.predict(grid))


def test_patience_uses_best_eligible_epoch_and_ignores_later_improvements():
    losses = np.full(LONG_EPOCH, 1.0)
    losses[2:4] -= MIN_IMPROVEMENT / 2
    losses[-1] = 0.1
    assert _checkpoint_epochs(losses) == (3, PATIENCE + 1)
    losses[2:4] -= MIN_IMPROVEMENT
    assert _checkpoint_epochs(losses) == (3, PATIENCE + 3)
    assert _checkpoint_epochs(np.linspace(1.0, 0.1, LONG_EPOCH)) == (LONG_EPOCH, None)
