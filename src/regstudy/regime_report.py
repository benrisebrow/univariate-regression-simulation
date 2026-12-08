"""Render the paired method-regimes study as prose and tables."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from regstudy.multidim_report import METHODS, METHOD_NAMES, _percent, _table, _title
from regstudy.oblique_report import _stratum
from regstudy.report import (
    INK, LEFT, MUTED, PAGE_SIZE, PALE, PDF_STYLE, RIGHT, TEAL, TEAL_PALE, WIDE,
    _effect_interval, _format_number, _heading, _label, _line, _paragraph, _pdf_file, _rect, _signed, _text,
)


STUDY = Path("followup/method-regimes")
SHAPES = {
    "smooth_transition": ("Broad transition", "g(z) = tanh(2(z₁ − 0.15))."),
    "sharp_transition": ("Sharp transition", "g(z) = tanh(12(z₁ − 0.15))."),
    "jump": ("Jump", "g(z) = sign(z₁ − 0.15). The value at the cutoff is +1."),
    "quadrants": ("Quadrants", "g(z) = sign(z₁) sign(z₂). Two boundaries divide four regions."),
    "two_ridges": ("Two smooth ridges", "g(z) = log cosh(4z₁) + 0.6 sin(πz₂)."),
    "radial_gaussian": ("Radial Gaussian", "g(z) = exp(−3 ∑ⱼ zⱼ²). The signal is rotation invariant."),
}
TRANSITIONS = ("smooth_transition", "sharp_transition", "jump")
ANGLES = {"aligned": "Aligned", "partial": "Half angle", "oblique": "Dense angle", "invariant": "Invariant"}
SETTING = ("shape", "orientation", "d", "n", "sigma")
FACTORIAL_CONTRASTS = {
    "rotation_partial_aligned": "Half − aligned",
    "rotation_oblique_aligned": "Dense − aligned",
    "sharp_minus_smooth": "Sharp − broad",
    "jump_minus_smooth": "Jump − broad",
}
FILES = (
    "performance", "scenario_outcomes", "rankings", "rank_summary", "contrast_summary",
    "sensitivity_summary", "sensitivity_settings", "spline_diagnostics", "spline_equivalence",
    "head_to_head_summary",
)
SOURCE = "https://github.com/benrisebrow/univariate-regression-simulation/blob/"
PRIOR = {
    "univariate": ("2afe405", "results/rank_summary.csv"),
    "budget": ("e1311b5", "followup/neural-budget/results/budget_summary.csv"),
    "padding": ("5fa72c1", "followup/multidimensional/results/contrast_summary.csv"),
    "oblique": ("dd21d09", "followup/oblique-signals/results/scenario_outcomes.csv"),
}


def _page(number, section, *, draft=False):
    fig = Figure(figsize=PAGE_SIZE, facecolor="white")
    _line(fig, LEFT, RIGHT, .949)
    _text(fig, LEFT, .966, "REGRESSION METHOD REGIMES", size=7.4, color=TEAL, weight="bold")
    _text(fig, RIGHT, .966, section.upper(), size=7.4, color=MUTED, ha="right")
    _line(fig, LEFT, RIGHT, .042)
    footer = "Development run" if draft else "Uniform-ball design · matched noisy test errors"
    _text(fig, LEFT, .027, footer, size=7.4, color=MUTED)
    _text(fig, RIGHT, .027, f"{number:02d}", size=7.4, color=MUTED, ha="right")
    return fig


def _effect(table, contrast, method=None, *, family=None, metric="test_mse", other=None,
            stratum="overall", level=None):
    rows = _stratum(table, stratum, level)
    rows = rows.loc[rows.contrast.eq(contrast) & rows.metric.eq(metric)]
    if family is not None:
        rows = rows.loc[rows.family.eq(family)]
    if method is not None:
        rows = rows.loc[rows.method_a.eq(method)]
    if other is None:
        if method is not None:
            rows = rows.loc[rows.method_b.isna()]
    else:
        rows = rows.loc[rows.method_b.eq(other)]
    return rows.iloc[0] if len(rows) else None


def _diff(row):
    return "—" if row is None else _signed(row.mean_difference)


def _ci(row):
    return "—" if row is None else _effect_interval(row)


def _brief_interval(row):
    if row is None:
        return "—"
    low = _format_number(row.ci_low, 3).replace("-", "−")
    high = _format_number(row.ci_high, 3).replace("-", "−")
    return f"{_diff(row)} [{low}, {high}]"


def _ranks(data, stratum="overall", level=None):
    return _stratum(data["rank_summary"], stratum, level).set_index("method").reindex(METHODS)


def _cover(fig, data):
    _heading(fig, "When do regression", .860, size=32)
    _heading(fig, "methods work well?", .805, size=32)
    _paragraph(fig, "A paired factorial study of transition sharpness, input orientation, training size "
               "and noise, with the same spline, forest and fixed neural net.", .743, width=76, size=12.4)
    outcomes = data["scenario_outcomes"]
    repeats = int(data["performance"].repetitions.max())
    _paragraph(fig, f"{len(outcomes)} settings · {repeats} repetitions per setting · 20,000 noisy test observations per repetition.",
               .657, size=10.0, color=TEAL)
    _label(fig, "Executive summary", .596)
    rank = _ranks(data)
    clear = [int(rank.loc[method, "clear_first"]) for method in METHODS]
    practical = [int(rank.loc[method, "practical_first"]) for method in METHODS]
    _paragraph(fig, f"The spline, forest and neural net recorded {clear[0]}, {clear[1]} and {clear[2]} clear "
               f"firsts, respectively. They recorded {practical[0]}, {practical[1]} and {practical[2]} practical "
               "firsts with a certified advantage greater than 0.02 MSE.", .561)

    effects = [_effect(data["contrast_summary"], "rotation_oblique_aligned", method, family="transition")
               for method in METHODS]
    if all(row is not None for row in effects):
        _paragraph(fig, f"Across the matched transitions, dense rotation changed noisy test MSE by "
                   f"{_diff(effects[0])} for spline, {_diff(effects[1])} for forest and {_diff(effects[2])} for neural net.", .478)
    guide = rank.near_best.astype(int)
    _paragraph(fig, f"The three methods were within 0.02 of the lowest observed mean in {guide.iloc[0]}, "
               f"{guide.iloc[1]} and {guide.iloc[2]} settings, respectively. That descriptive margin can include "
               "several methods in one setting.", .409)
    _paragraph(fig, "The matched comparisons keep the signal and realised responses fixed when the inputs "
               "are rotated. Comparing sharpness changes the signal along a fixed direction. The transfer "
               "checks ask whether the resulting guidance extends to two directions and a radial surface.", .326)
    _label(fig, "How to use the results", .231)
    _paragraph(fig, "The decision guide combines support counts with effect sizes for this set of signals and "
               "fixed method settings. Its training-size and noise findings apply within the matched design.", .198)


def _design(fig):
    _title(fig, "What the experiment changes")
    _label(fig, "Signals and matched observations", .833)
    _paragraph(fig, "Latent inputs Z are uniform on the unit ball in d = 2 or 5. Observed inputs are (ZQ + 1)/2 "
               "for an orthogonal matrix Q. The transition direction is the first axis, the dense unit diagonal, "
               "or its half-angle counterpart. The dense angles are 45° and 63.4°, respectively.", .801)
    _paragraph(fig, "The transition shapes use tanh slopes 2 and 12 and a jump, all at the same cutoff 0.15. "
               "Each signal is population-centred and scaled to variance one. Within an orientation pair the "
               "training and test response arrays are identical, including their realised Gaussian noise.", .731)
    _paragraph(fig, "The training sizes are 500 and 2,000, with noise σ of 0.25 or 1. Shared latent draws and "
               "noise innovations couple sample sizes and noise scales within each dimension and repetition. "
               "The 20,000 test observations per repetition are independent of training.", .661)
    _paragraph(fig, "The transfer signals are a two-boundary quadrant, a smooth sum of two ridges and an invariant "
               "nonpolynomial radial Gaussian. Each receives its own population standardisation.", .592, size=8.7)

    _label(fig, "Three fixed fitting procedures", .521)
    _paragraph(fig, "Spline. The joint thin-plate regression spline selects smoothness by training GCV. Penalty "
               "orders are 2 and 3 and nominal basis limits are 36 and 72 at d = 2 and 5, respectively.", .488)
    _paragraph(fig, "Forest. The fixed specification uses 64 bootstrap trees, all available inputs at each split, "
               "and a minimum leaf size of three.", .434)
    _paragraph(fig, "Neural net. One 128-unit ReLU hidden layer feeds an affine output. Full-batch Adam uses "
               "1,600 updates at learning rate 0.01 and zero weight decay, with 80% of training observations. "
               "The separate full-data sensitivity uses the same initial state and update budget.", .375)

    _label(fig, "Loss and paired inference", .295)
    _paragraph(fig, "Noisy test MSE is primary. Signal MSE compares the same predictions with the known mean "
               "function and serves as a diagnostic. All fitting uses observed training data.", .263)
    _paragraph(fig, "Primary decisions use simultaneous paired 95% intervals for the three method pairs in each "
               "setting. A practical winner also needs both upper endpoints below −0.02. Secondary estimates "
               "preserve the shared data blocks when combining cells.", .195)
    _paragraph(fig, "PROTOCOL.md fixes all formulas, seed streams, fitting parameters, diagnostic settings and aggregation rules.",
               .102, size=8.4)


def _prior_page(fig, prior):
    _title(fig, "What the preceding studies add")
    _paragraph(fig, "The earlier studies changed the signal collection, estimators or covariate distribution. "
               "Their empirical results motivate the controlled comparisons here.", .846)
    old = prior["univariate"].query("stratum == 'overall'").set_index("method")
    _label(fig, "Univariate curves", .753)
    _paragraph(fig, f"The cubic smoothing spline earned {int(old.loc['smoothing_spline', 'clear_first'])} clear "
               f"firsts. Local linear regression had the smallest average excess MSE "
               f"({_format_number(old.loc['local_linear', 'mean_excess_mse'])}) relative to the per-setting leader.", .721)
    _prior_link(fig, "univariate", .666, "Published univariate ranking table")

    budget = prior["budget"].query("stratum == 'overall'").set_index("contrast")
    expanded = budget.loc["wide_long_vs_narrow_short"]
    local = budget.loc["wide_long_vs_local_linear"]
    _label(fig, "Wider and longer fixed neural training", .602)
    _paragraph(fig, f"The expanded fixed network changed average test MSE by {_signed(expanded.mean_difference)} "
               f"({_percent(expanded.percent_change, signed=True)}) relative to the original fixed network. "
               f"Expanded fixed minus local linear averaged {_signed(local.mean_difference)} MSE.", .570)
    _prior_link(fig, "budget", .509, "Published neural budget contrasts")

    pad = prior["padding"].query("stratum == 'overall' and contrast == 'padding_fixed_2_to_5' and method_b.isna()",
                                 engine="python").set_index("method_a")
    shares = [_percent(pad.loc[method, "percent_change"], signed=True) for method in METHODS]
    _label(fig, "Irrelevant coordinates in the product-uniform design", .445)
    _paragraph(fig, f"Padding an identical one-coordinate signal from d = 2 to 5 changed mean MSE by "
               f"{shares[0]} for spline, {shares[1]} for forest and {shares[2]} for the neural net. "
               "The forest was least sensitive to these extra independent inputs.", .413)
    _prior_link(fig, "padding", .351, "Published dimension-padding contrasts")

    prior_ridges = prior["oblique"].loc[lambda table: table["shape"].ne("radial_quadratic")]
    aligned = int(prior_ridges.query("orientation == 'aligned'").winner.eq("neural_fixed").sum())
    oblique = int(prior_ridges.query("orientation == 'oblique'").winner.eq("neural_fixed").sum())
    _label(fig, "Oblique ridge signals on the ball", .288)
    _paragraph(fig, f"The neural net earned {aligned} clear firsts among the 42 aligned ridge settings and "
               f"{oblique} among the 42 matched oblique settings. Here the same geometry isolates three "
               "degrees of transition sharpness and adds an intermediate angle.", .256)
    _prior_link(fig, "oblique", .194, "Published oblique-signal setting outcomes")
    _paragraph(fig, "These counts describe their own candidate sets and scenario collections.", .099, size=8.4)


def _prior_link(fig, key, y, label):
    commit, path = PRIOR[key]
    _text(fig, LEFT, y, label, size=8.3, color=TEAL, url=f"{SOURCE}{commit}/{path}")


def _rank_page(fig, data):
    _title(fig, "Clear and practical first places")
    _paragraph(fig, "A clear first beats both rivals under simultaneous paired intervals. A practical first "
               "certifies a larger-than-0.02 MSE improvement against both. A method is descriptively near "
               "best when its observed mean is within 0.02 of the minimum.", .846)
    _label(fig, "Primary results across all settings", .749)
    rows = []
    for method, row in _ranks(data).iterrows():
        rows.append((METHOD_NAMES[method], int(row.lowest_mean), int(row.clear_first), int(row.practical_first),
                     int(row.near_best), int(row.unresolved), _format_number(row.mean_excess_mse)))
    _table(fig, ("Method", "Lowest mean", "Clear first", "Practical first", "Near best", "Unresolved rank", "Excess MSE"),
           (.093, .333, .434, .549, .646, .791, .903), rows, top=.711, spacing=.038, size=7.6)
    total = len(data["scenario_outcomes"])
    positions = _ranks(data)
    _paragraph(fig, f"{total - int(positions.clear_first.sum())} of {total} settings had no clear winner and "
               f"{total - int(positions.practical_first.sum())} had no practical winner. Excess MSE averages "
               "loss above each setting’s observed minimum.", .556, size=8.5)

    _label(fig, "Practical first places by dimension, size and noise", .466)
    rows = []
    for stratum, values, symbol in (("d", (2, 5), "d"), ("n", (500, 2000), "n"), ("sigma", (0.25, 1), "σ")):
        for value in values:
            group = _ranks(data, stratum, value)
            if group.empty or group.settings.isna().any():
                continue
            count = int(group.settings.iloc[0])
            wins = tuple(map(int, group.practical_first))
            value_text = f"{value:,}" if stratum == "n" else f"{value:g}"
            rows.append((f"{symbol} = {value_text}", count, *wins, count - sum(wins)))
    _table(fig, ("Setting group", "Settings", "Spline", "Forest", "Neural net", "No practical winner"),
           (.093, .347, .443, .545, .670, .903), rows, top=.426, spacing=.034)
    _paragraph(fig, "The saved ranking table gives every method’s supported rank range and separate clear, "
               "practical and near-best indicators for every setting.", .139, size=8.5)


def _head_to_head(fig, summary):
    _title(fig, "Neural net versus each alternative")
    _paragraph(fig, "Neural Δ is neural test MSE minus the other method’s test MSE on the same repetitions. "
               "A negative difference favours the neural net. Relative Δ divides by the mean reference loss.", .846)
    _label(fig, "Paired estimates and setting-level simultaneous decisions", .752)
    rows = []
    material_rows = []
    for orientation, label in ANGLES.items():
        group = _stratum(summary, "orientation", orientation)
        counts = []
        for method in METHODS[:2]:
            match = group.loc[group.method_b.eq(method)]
            if not match.empty:
                row = match.iloc[0]
                rows.append((label, METHOD_NAMES[method], _diff(row), _ci(row), _percent(row.percent_change, signed=True),
                             int(row.neural_supported), int(row.competitor_supported), int(row.unresolved)))
                counts.extend((int(row.neural_practical), int(row.competitor_practical)))
        if len(counts) == 4:
            material_rows.append((label, *counts))
    _table(fig, ("Angle", "Opponent", "Neural Δ", "95% CI", "Relative Δ", "Neural lower", "Opp. lower", "Unresolved"),
           (.093, .200, .361, .554, .643, .738, .820, .904), rows, top=.713, spacing=.034, size=7.3, left_columns=(0, 1))

    _label(fig, "Head-to-head advantages certified beyond 0.02 MSE", .379)
    _table(fig, ("Angle", "Neural over spline", "Spline over neural", "Neural over forest", "Forest over neural"),
           (.093, .367, .543, .729, .904), material_rows, top=.340, spacing=.035, size=7.6)
    _paragraph(fig, "Half-angle cases include the three transitions. Aligned and dense cases also include "
               "the two-direction transfer signals. The invariant cases are radial. The matched estimates "
               "on the next page isolate orientation within a signal family.", .143, size=8.5)


def _factorial(fig, summary):
    _title(fig, "Orientation and sharpness")
    _paragraph(fig, "The factorial crosses three transition profiles with three angles at the same cutoff. "
               "The differences below use the same repetition blocks. A positive value means worse noisy "
               "prediction for the angle or profile named first.", .846)
    _label(fig, "Average noisy test effects for the factorial transitions", .752)
    rows = []
    for contrast, label in FACTORIAL_CONTRASTS.items():
        for method in METHODS:
            row = _effect(summary, contrast, method, family="transition")
            relative = "—" if row is None else _percent(row.percent_change, signed=True)
            rows.append((label, METHOD_NAMES[method], _diff(row), _ci(row), relative))
    _table(fig, ("Contrast", "Method", "MSE change", "95% CI", "Relative change"),
           (.093, .285, .513, .741, .903), rows, top=.713, spacing=.026, size=7.7, left_columns=(0, 1))

    _label(fig, "Rotation effects within each profile", .345)
    rows = []
    for shape in TRANSITIONS:
        for contrast, label in list(FACTORIAL_CONTRASTS.items())[:2]:
            estimates = [_effect(summary, contrast, method, family="transition", stratum="shape", level=shape)
                         for method in METHODS]
            gap = _effect(summary, contrast, "random_forest", other="neural_fixed", family="transition",
                          stratum="shape", level=shape)
            rows.append((SHAPES[shape][0], label, *map(_diff, estimates), _brief_interval(gap)))
    _table(fig, ("Profile", "Angle contrast", "Spline Δ", "Forest Δ", "Neural Δ", "Forest − neural Δ [95% CI]"),
           (.093, .253, .476, .562, .648, .903), rows, top=.307, spacing=.031, size=7.3, left_columns=(0, 1))
    forest = [_effect(summary, "rotation_oblique_aligned", "random_forest", family="transition",
                      stratum="d", level=d) for d in (2, 5)]
    if all(row is not None for row in forest):
        _paragraph(fig, f"For forest, dense rotation changed transition MSE by {_diff(forest[0])} at d = 2 "
                   f"and {_diff(forest[1])} at d = 5. The saved contrast tables give the remaining paired intervals.",
                   .080, size=8.4)


def _sample_noise(fig, summary):
    _title(fig, "Sample size, noise and signal loss")
    _paragraph(fig, "The training-size comparison uses 2,000 minus 500 training observations with shared "
               "test responses. Signal MSE uses the paired predictions against the noiseless test mean. "
               "The two kinds of loss are reported separately.", .846)
    _label(fig, "Effect of increasing the training sample", .748)
    rows = []
    for family, label in (("transition", "Factorial transitions"), ("transfer", "Transfer checks"), ("control", "Radial control")):
        for method in METHODS:
            test = _effect(summary, "n2000_minus_n500", method, family=family)
            signal = _effect(summary, "n2000_minus_n500", method, family=family, metric="signal_mse")
            rows.append((label, METHOD_NAMES[method], _diff(test), _ci(test), _diff(signal)))
    _table(fig, ("Signal group", "Method", "Noisy MSE Δ", "95% CI", "Signal MSE Δ"),
           (.093, .284, .503, .736, .903), rows, top=.708, spacing=.032, size=7.7, left_columns=(0, 1))

    _label(fig, "Dense-angle effect on the transitions by noise level", .368)
    rows = []
    for sigma in (0.25, 1.0):
        for method in METHODS:
            test = _effect(summary, "rotation_oblique_aligned", method, family="transition", stratum="sigma", level=sigma)
            signal = _effect(summary, "rotation_oblique_aligned", method, family="transition", metric="signal_mse",
                             stratum="sigma", level=sigma)
            rows.append((f"σ = {sigma:g}", METHOD_NAMES[method], _diff(test), _ci(test), _diff(signal)))
    _table(fig, ("Noise", "Method", "Noisy MSE Δ", "95% CI", "Signal MSE Δ"),
           (.093, .284, .503, .736, .903), rows, top=.329, spacing=.033, size=7.7, left_columns=(0, 1))
    _paragraph(fig, "The saved tables also report the paired signal-loss intervals. The noisy outcome determines all primary ranks.",
               .081, size=8.4)


def _transfer(fig, data):
    _title(fig, "Beyond a single transition")
    _paragraph(fig, "The quadrant signal crosses two discontinuities. The smooth ridge sum combines two "
               "different one-dimensional functions. The radial Gaussian depends on distance from the centre "
               "and is smooth without being a polynomial.", .846)
    _label(fig, "Average losses across the transfer settings", .746)
    transfer = data["performance"].loc[lambda rows: ~rows["shape"].isin(TRANSITIONS)]
    groups = transfer.groupby(["shape", "orientation", "method"])[["mean_mse", "mean_signal_mse"]].mean()
    rows = []
    for shape in ("quadrants", "two_ridges", "radial_gaussian"):
        orientations = ("invariant",) if shape == "radial_gaussian" else ("aligned", "oblique")
        for orientation in orientations:
            cells = [groups.loc[shape, orientation, method] for method in METHODS
                     if (shape, orientation, method) in groups.index]
            if len(cells) == len(METHODS):
                vals = [_format_number(cell[metric], 4) for cell in cells for metric in ("mean_mse", "mean_signal_mse")]
                rows.append((SHAPES[shape][0], ANGLES[orientation], *vals))
    _table(fig, ("Signal", "Angle", "Spline", "Signal", "Forest", "Signal", "Neural", "Signal"),
           (.093, .275, .446, .537, .630, .722, .813, .903), rows, top=.708, spacing=.037, size=7.4, left_columns=(0, 1))
    _paragraph(fig, "Each method’s first column is noisy test MSE. Its second is signal MSE on the same predictions.", .484, size=8.5)

    _label(fig, "Matched dense rotation effects for the two-direction signals", .411)
    rows = []
    summary = data["contrast_summary"]
    for shape in ("quadrants", "two_ridges"):
        for method in METHODS:
            row = _effect(summary, "rotation_oblique_aligned", method, family="transfer", stratum="shape", level=shape)
            rows.append((SHAPES[shape][0], METHOD_NAMES[method], _diff(row), _ci(row)))
    _table(fig, ("Signal", "Method", "Noisy MSE Δ", "95% CI"), (.093, .314, .655, .903), rows,
           top=.372, spacing=.034, size=7.9, left_columns=(0, 1))
    _paragraph(fig, "The radial Gaussian has an invariant presentation. Its appendix gives method performance by dimension, size and noise.",
               .103, size=8.4)


def _sensitivity(fig, data):
    _title(fig, "Giving the neural net all training data")
    _paragraph(fig, "In eight prespecified d = 5 settings at n = 2,000, the diagnostic network trains on all 2,000 "
               "observations with the original initial state and update budget. The primary neural fit uses 1,600. "
               "The additional fits use the same test datasets and stay outside the primary ranking.", .846)
    _label(fig, "Paired average change in the sentinel settings", .746)
    ids = {"full_minus_80_percent": "Full net − 80% net", "full_minus_spline": "Full net − spline",
           "full_minus_forest": "Full net − forest"}
    summary = data["sensitivity_summary"]
    rows = []
    for contrast, name in ids.items():
        test = _effect(summary, contrast, family="all")
        signal = _effect(summary, contrast, family="all", metric="signal_mse")
        rows.append((name, _diff(test), _ci(test), _diff(signal)))
    _table(fig, ("Contrast", "Noisy MSE Δ", "95% CI", "Signal MSE Δ"), (.093, .470, .727, .903), rows,
           top=.709, spacing=.038)
    _paragraph(fig, "Negative changes favour the full-data net. The held-out observations enter training only in this diagnostic.",
               .554, size=8.5)

    _label(fig, "Individual sensitivity settings", .479)
    settings = data["sensitivity_settings"].query("metric == 'test_mse'")
    rows = []
    for (shape, orientation, sigma), group in settings.groupby(["shape", "orientation", "sigma"], sort=False):
        by_contrast = group.set_index("contrast")
        effects = [by_contrast.loc[contrast] if contrast in by_contrast.index else None for contrast in ids]
        rows.append((SHAPES[shape][0], ANGLES[orientation], f"{sigma:g}", *map(_diff, effects)))
    _table(fig, ("Signal", "Angle", "σ", "Full − 80% net", "Full − spline", "Full − forest"),
           (.093, .285, .452, .614, .764, .903), rows, top=.438, spacing=.033, size=7.8, left_columns=(0, 1))
    _paragraph(fig, "The saved sensitivity tables include nominal paired confidence intervals for each setting and both losses.",
               .113, size=8.4)


def _guide(fig, data):
    _title(fig, "An empirical method-use guide")
    _paragraph(fig, "Compare the near-best coverage in each listed group. The practical-first column names "
               "the method with the most certified wins beyond 0.02 MSE. A pattern in this table describes "
               "these signals and settings.", .846)
    _label(fig, "Observed near-best coverage and practical firsts", .746)
    regimes = (
        ("Broad transition", "smooth_transition", None),
        ("Sharp transition", "sharp_transition", None),
        ("Aligned jump", "jump", "aligned"),
        ("Dense-angle jump", "jump", "oblique"),
        ("Aligned quadrants", "quadrants", "aligned"),
        ("Dense-angle quadrants", "quadrants", "oblique"),
        ("Dense two-ridge sum", "two_ridges", "oblique"),
        ("Radial Gaussian", "radial_gaussian", "invariant"),
    )
    rows = []
    rankings = data["rankings"]
    for label, shape, orientation in regimes:
        group = rankings.loc[rankings["shape"].eq(shape)]
        if orientation is not None:
            group = group.loc[group.orientation.eq(orientation)]
        if group.empty:
            continue
        used = group.groupby("method")[["near_best", "practical_winner"]].sum().reindex(METHODS)
        maximum = int(used.practical_winner.max())
        leaders = used.index[used.practical_winner.eq(maximum)]
        if maximum and len(leaders) == 1:
            practical = f"{METHOD_NAMES[leaders[0]]} ({maximum})"
        elif maximum:
            practical = f"Tie ({maximum} each)"
        else:
            practical = "None"
        rows.append((label, len(group) // len(METHODS), *map(int, used.near_best), practical))
    _table(fig, ("Signal regime", "Settings", "Spline", "Forest", "Neural net", "Practical-first leader"),
           (.093, .371, .470, .561, .666, .903), rows, top=.708, spacing=.032, size=7.8)
    _paragraph(fig, "Near-best counts can overlap. Angles and sharpness describe properties of the simulated truth. "
               "In applications these properties and the relevant sample information may need to be learned.", .397, size=8.5)
    equivalence = _stratum(data["spline_equivalence"], "overall")
    if not equivalence.empty:
        maximum = equivalence.max_abs_mse_difference.max()
        failures = int(equivalence.above_tolerance.sum())
        spline = _stratum(data["spline_diagnostics"], "overall").iloc[0]
        _paragraph(fig, f"Spline rotation checks had maximum difference {maximum:.2e} and {failures:,} violations "
                   f"of the scaled 10⁻⁸ tolerance. Of the spline fits, {_percent(100 * spline.near_basis_fraction)} "
                   "reached 90% of the basis limit.", .350, size=8.3)

    _label(fig, "Scope and reproducibility", .306)
    performance = data["performance"]
    failed = int(performance.failed.sum())
    _paragraph(fig, f"The saved summaries record {failed:,} failed primary fits. All successful finite losses "
               "enter the analysis. The audit verifies coverage and common data seeds and replays selected fits.", .273, size=8.7)
    _paragraph(fig, "The forest uses axis-aligned splits. The ReLU network can place hinges along general "
               "directions, and its success depends on approximation and training. The spline uses Euclidean "
               "geometry with a finite basis. These mechanisms motivate the design and remain fixed here.", .213, size=8.7)
    _paragraph(fig, "PROTOCOL.md defines the design and decisions. README.md gives the locked rerun, analysis, "
               "audit and PDF commands. The appendices report every primary setting.", .121, size=8.5)


def _appendix(fig, data, shape):
    name, formula = SHAPES[shape]
    _title(fig, name)
    _paragraph(fig, formula, .846, size=8.9)
    value_cols = np.array((.228, .432, .636))[:, None] + np.array((0, .051, .102, .153))
    head = .789
    for method, cols in zip(METHODS, value_cols, strict=True):
        _text(fig, float(np.mean(cols)), head + .012, METHOD_NAMES[method], size=8.0, weight="bold", color=TEAL, ha="center")
        for x, label in zip(cols, ("Mean", "Median", "MC SE", "Signal"), strict=True):
            _text(fig, x, head - .007, label, size=6.9, weight="bold", ha="center")
    _text(fig, .122, head - .007, "n", size=7.0, weight="bold", ha="right")
    _text(fig, .172, head - .007, "σ", size=7.0, weight="bold", ha="right")
    _text(fig, .905, head + .012, "Clear winner", size=7.3, weight="bold", ha="right")
    means = data["performance"].set_index([*SETTING, "method"])
    outcomes = data["scenario_outcomes"]
    subset = outcomes.loc[outcomes["shape"].eq(shape)]
    y = .760
    for d in sorted(subset.d.unique()):
        for orientation, label in ANGLES.items():
            group = subset.loc[subset.d.eq(d) & subset.orientation.eq(orientation)].sort_values(["sigma", "n"])
            if group.empty:
                continue
            _rect(fig, LEFT, y - .007, WIDE, .016, PALE)
            _text(fig, LEFT + .006, y, f"Dimension {d} · {label}", size=7.7, weight="bold")
            y -= .018
            for row in group.itertuples(index=False):
                _text(fig, .122, y, f"{row.n:,}", size=7.0, ha="right")
                _text(fig, .172, y, f"{row.sigma:g}", size=7.0, ha="right")
                key = (shape, row.orientation, row.d, row.n, row.sigma)
                for method, cols in zip(METHODS, value_cols, strict=True):
                    fit = means.loc[(*key, method)]
                    best = method == row.lowest_mean_method
                    if best:
                        _rect(fig, cols[0] - .024, y - .0061, .047, .0122, TEAL_PALE)
                    values = (fit.mean_mse, fit.median_mse, fit.mcse, fit.mean_signal_mse)
                    for x, value in zip(cols, values, strict=True):
                        _text(fig, x, y, _format_number(value), size=6.55, ha="center",
                              color=TEAL if best and x == cols[0] else INK,
                              weight="bold" if best and x == cols[0] else "normal")
                clear = row.winner in METHOD_NAMES
                winner = METHOD_NAMES[row.winner] if clear else "Unresolved"
                if clear and row.practical_winner == row.winner:
                    winner += " *"
                _text(fig, .905, y, winner, size=7.0, color=TEAL if clear else MUTED,
                      weight="bold" if clear else "normal", ha="right")
                _line(fig, LEFT, RIGHT, y - .007)
                y -= .017
            y -= .007
    _paragraph(fig, "The first three columns for each method summarise noisy test MSE. Signal is mean signal MSE. "
               "Teal marks the lowest noisy mean. An asterisk indicates a practical winner. The performance CSV "
               "includes the signal median and Monte Carlo SE.", max(.075, y - .014), size=8.4)


def build_report(results, output, *, prior_root=Path(".")):
    """Build the study PDF from its own results and published prior summaries."""
    results, output, prior_root = map(Path, (results, output, prior_root))
    data = {name: pd.read_csv(results / f"{name}.csv") for name in FILES}
    prior = {name: pd.read_csv(prior_root / path) for name, (_, path) in PRIOR.items()}
    pages = [
        ("Study summary", _cover, (data,)),
        ("Experimental design", _design, ()),
        ("Prior evidence", _prior_page, (prior,)),
        ("Primary comparison", _rank_page, (data,)),
        ("Paired comparison", _head_to_head, (data["head_to_head_summary"],)),
        ("Factorial effects", _factorial, (data["contrast_summary"],)),
        ("Sample size and noise", _sample_noise, (data["contrast_summary"],)),
        ("Transfer checks", _transfer, (data,)),
        ("Neural sensitivity", _sensitivity, (data,)),
        ("Empirical guide", _guide, (data,)),
    ]
    present = set(data["scenario_outcomes"]["shape"])
    pages += [("Setting-level results", _appendix, (data, shape)) for shape in SHAPES if shape in present]
    draft = len(data["scenario_outcomes"]) != 112 or not data["performance"].repetitions.eq(100).all()
    output.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(PDF_STYLE), _pdf_file(output, "When do regression methods work well?") as pdf:
        for number, (section, draw, args) in enumerate(pages, 1):
            fig = _page(number, section, draft=draft)
            draw(fig, *args)
            pdf.savefig(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY / "results")
    parser.add_argument("--output", type=Path, default=STUDY / "report.pdf")
    parser.add_argument("--prior-root", type=Path, default=Path("."))
    args = parser.parse_args()
    build_report(args.results, args.output, prior_root=args.prior_root)


if __name__ == "__main__":
    main()
