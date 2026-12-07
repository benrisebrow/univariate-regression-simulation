"""Build the prose-and-table report for the multidimensional simulation."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from regstudy.report import (
    FAINT, INK, LEFT, MUTED, PAGE_SIZE, PALE, PDF_STYLE, RIGHT, TEAL, TEAL_PALE, WIDE,
    _effect_interval, _format_number, _heading, _label, _line, _paragraph, _pdf_file, _rect, _signed, _text,
)


STUDY = Path("followup/multidimensional")
METHODS = ("smoothing_spline", "random_forest", "neural_fixed")
METHOD_NAMES = dict(zip(METHODS, ("Spline", "Forest", "Neural net"), strict=True))
SHAPES = {
    "linear": "Linear",
    "sigmoid": "Sigmoid",
    "sine_high": "High-frequency sinusoid",
    "blocks": "Donoho–Johnstone Blocks",
    "cusp_sharp": "Sharp cusp",
    "weierstrass_050": "Finite Weierstrass α = 0.50",
}
LAYOUTS = {
    "fixed": "Fixed relevance",
    "stable": "Stable relevance",
    "switching": "Switching relevance",
    "stable_two": "Stable two-coordinate",
    "switching_two": "Switching two-coordinate",
}
REGIONS = ("left_interior", "right_interior", "boundary")
DIMENSIONS = (2, 3, 5)
SETTING = ("shape", "layout", "d", "n", "sigma")
NO_WINNER = "NO CLEAR WINNER"
PADDING = {
    "padding_fixed_2_to_3": "Fixed d = 2 → 3",
    "padding_fixed_2_to_5": "Fixed d = 2 → 5",
    "padding_switching_3_to_5": "Switching d = 3 → 5",
}
CLEAN_SWITCH = {f"switching_vs_stable_d{d}": d for d in (3, 5)}
SPECIAL_SWITCH = {
    "switching_vs_stable_d2": "d = 2 routing case",
    "switching_two_vs_stable_two_d5": "d = 5 two-coordinate",
}
FILES = ("performance", "scenario_outcomes", "rank_summary", "regional_performance", "contrast_summary", "spline_diagnostics")


def _page(number, section, *, draft=False):
    fig = Figure(figsize=PAGE_SIZE, facecolor="white")
    _line(fig, LEFT, RIGHT, .949)
    _text(fig, LEFT, .966, "MULTIDIMENSIONAL REGRESSION SIMULATION", size=7.4, color=TEAL, weight="bold")
    _text(fig, RIGHT, .966, section.upper(), size=7.4, color=MUTED, ha="right")
    _line(fig, LEFT, RIGHT, .042)
    footer = "Development run" if draft else "Uniform design · matched noisy prediction errors"
    _text(fig, LEFT, .027, footer, size=7.4, color=MUTED)
    _text(fig, RIGHT, .027, f"{number:02d}", size=7.4, color=MUTED, ha="right")
    return fig


def _title(fig, value, y=.898):
    _heading(fig, value, y, size=24 if len(value) > 34 else 27)


def _table(fig, headings, columns, rows, *, top, spacing=.034, size=8.0, left_columns=(0,)):
    _rect(fig, LEFT, top - .015, WIDE, .030, PALE)
    for col, (x, heading) in enumerate(zip(columns, headings, strict=True)):
        _text(fig, x, top, heading, size=size, weight="bold", ha="left" if col in left_columns else "right")
    for i, values in enumerate(rows, 1):
        y = top - spacing * i
        _line(fig, LEFT, RIGHT, y - spacing/2, color=FAINT)
        for col, (x, value) in enumerate(zip(columns, values, strict=True)):
            _text(fig, x, y, str(value), size=size, ha="left" if col in left_columns else "right")


def _percent(value, *, signed=False):
    if not np.isfinite(value):
        return "—"
    return (f"{value:+.1f}%".replace("-", "−") if signed else f"{value:.1f}%")


def _contrast(table, comparison, method, *, metric="total", other="", stratum="overall", level=None):
    mask = (table.contrast.eq(comparison) & table.metric.eq(metric) & table.method_a.eq(method)
            & table.method_b.fillna("").eq(other) & table.stratum.eq(stratum))
    if level is not None:
        mask &= table.level.astype(str).eq(str(level))
    selected = table.loc[mask]
    return selected.iloc[0] if len(selected) else None


def _delta(row):
    return "—" if row is None else _signed(row.mean_difference)


def _estimate(row):
    return ("—", "—", "—") if row is None else (_delta(row), _effect_interval(row), _percent(row.percent_change, signed=True))


def _compact_interval(row):
    if row is None:
        return "—"
    lower = _format_number(row.ci_low, 4).replace("-", "−")
    upper = _format_number(row.ci_high, 4).replace("-", "−")
    return f"{_delta(row)} [{lower}, {upper}]"


def _rank_rows(table, stratum="overall", level=None):
    selected = table.loc[table.stratum.eq(stratum)]
    if level is not None:
        selected = selected.loc[selected.level.astype(str).eq(str(level))]
    return selected.set_index("method").reindex(METHODS)


def _method_combinations(summary, contrast, metric="total"):
    for left, right in combinations(METHODS, 2):
        row = _contrast(summary, contrast, left, metric=metric, other=right)
        if row is None:
            reverse = _contrast(summary, contrast, right, metric=metric, other=left)
            if reverse is not None:
                row = reverse.copy()
                row.mean_difference = -reverse.mean_difference
                row.ci_low, row.ci_high = -reverse.ci_high, -reverse.ci_low
        yield left, right, row


def _cover(fig, data):
    _heading(fig, "Regression with changing", .860, size=32)
    _heading(fig, "feature relevance", .805, size=32)
    _paragraph(fig, "A paired simulation in two, three and five dimensions with a joint thin-plate spline, "
               "a random forest and a fixed neural network.", .743, width=76, size=12.4)
    performance, outcomes, contrast = (data[name] for name in ("performance", "scenario_outcomes", "contrast_summary"))
    repetitions = int(performance.repetitions.max())
    _paragraph(fig, f"{len(outcomes):,} settings · {repetitions:,} repetitions per setting · 20,000 noisy test observations per pair.",
               .666, size=10.0, color=TEAL)
    if repetitions == 100:
        _paragraph(fig, "The pilot projected about 104 minutes at 200 repetitions on four CPUs. The study used "
                   "the registered 100-repetition fallback, chosen before main losses were analysed.", .632, size=8.2)
    _label(fig, "Executive summary", .597)
    ranks = _rank_rows(data["rank_summary"])
    clear = int(ranks.clear_first.sum())
    highest = int(ranks.clear_first.max())
    leaders = ranks.index[ranks.clear_first.eq(highest)]
    if highest > 0 and len(leaders) == 1:
        wins = f"{METHOD_NAMES[leaders[0]]} had the most clear first-place finishes ({highest}). "
    elif highest > 0:
        wins = f"{len(leaders)} methods shared the highest clear-win count ({highest} each). "
    else:
        wins = ""
    _paragraph(fig, wins + f"The simultaneous intervals left {len(outcomes) - clear} of {len(outcomes)} "
               "settings without a clear winner.", .565)

    pad = [_contrast(contrast, "padding_fixed_2_to_5", method) for method in METHODS]
    if all(row is not None for row in pad):
        _paragraph(fig, f"Adding three inactive coordinates to the same fixed signal changed mean test MSE by "
                   f"{_delta(pad[0])} for spline, {_delta(pad[1])} for forest and {_delta(pad[2])} for the neural net.", .495)
    switch = [_contrast(contrast, "switching_vs_stable_d5", method) for method in METHODS]
    if all(row is not None for row in switch):
        _paragraph(fig, f"At d = 5, switching the right-hand response coordinate changed mean test MSE by "
                   f"{_delta(switch[0])}, {_delta(switch[1])} and {_delta(switch[2])} for spline, forest and neural net, "
                   "respectively. The stable and switching signals share a boundary, taper and branch shapes.", .425)
    _paragraph(fig, "The body separates coordinate padding, clean switching, the two-dimensional routing case, "
               "and the five-dimensional two-coordinate case. Tables at the end give the full setting-level results.", .335)
    _label(fig, "Reading the differences", .231)
    _paragraph(fig, "Padding effects subtract the smaller input dimension. Switching effects subtract stable "
               "relevance. A positive difference means higher noisy test MSE in the padded or switching setting.", .199)


def _design(fig):
    _title(fig, "Design and methods")
    _label(fig, "Signals and shared observations", .832)
    _paragraph(fig, "Independent coordinates follow Uniform[0, 1]. Responses add independent Gaussian noise "
               "with σ of 0.25 or 1 to a population-centred, unit-variance signal. Training sizes are 100, 500 "
               "and 2,000. Each repetition has 20,000 fresh noisy test observations.", .800)
    _paragraph(fig, "Within each sample size, noise level and repetition, settings use the relevant columns of "
               "common five-dimensional training and test draws and share the realised noise. The training "
               "draws are independent of the test draws. All three estimators receive all input coordinates.", .728)
    _paragraph(fig, "The six original curves provide the branch response h. Fixed relevance uses h(X₂). The "
               "region layouts reverse the sign on the right of X₁ = 0.5 and use the taper "
               "a(X₁) = min(1, 20|X₁ − 0.5|). The original curve’s shape is retained away from the band [0.45, 0.55].", .656)

    _label(fig, "Prespecified fits", .565)
    _paragraph(fig, "Thin-plate spline. A joint fit uses deterministic farthest-point training centres and "
               "polynomials of degree below the penalty order. The orders at dimensions 2, 3 and 5 are 2, 2 "
               "and 3. The nominal bases contain up to 36, 48 and 72 terms, respectively.", .533)
    _paragraph(fig, "Spline GCV uses training residuals and effective degrees of freedom. Its grid uses scaled "
               "powers of ten from −12 to 4 in half-step increments, plus the two smoothing limits. See the "
               "protocol for the null space, penalty scaling and exact tie rule.", .461)
    _paragraph(fig, "Random forest. The original specification uses 64 bootstrap trees with a minimum leaf "
               "size of three and all coordinates available at each split. The same specification applies "
               "throughout the study.", .389)
    _paragraph(fig, "Neural network. The fixed predictor uses a single 128-unit ReLU hidden layer, 1,600 "
               "full-batch Adam updates, learning rate 0.01 and zero weight decay. The inherited 80/20 split gives "
               "80, 400 or 1,600 training cases. Validation observations never enter the updates.", .317)

    _label(fig, "Paired inference", .227)
    _paragraph(fig, "Ranks use paired t intervals with Bonferroni adjustment over three primary comparisons "
               "within each setting. Planned contrasts average setting effects within matched repetition blocks, "
               "then combine uncertainty across independent blocks. The protocol records the two procedures.", .195)
    _paragraph(fig, "Conditional errors use independent noisy test observations within the left and right "
               "interiors and the boundary band. Primary ranking always uses the whole test sample.", .113, size=8.5)


def _rankings(fig, data):
    _title(fig, "Clear wins and placements")
    _paragraph(fig, "A clear first place requires the lowest observed mean MSE and a simultaneous paired "
               "interval in its favour against both competitors. The rank of each method is unresolved when "
               "the comparisons permit more than one position.", .846)
    _label(fig, "Primary placements across all settings", .748)
    ranks = _rank_rows(data["rank_summary"])
    rows = []
    for method, row in ranks.iterrows():
        rows.append((METHOD_NAMES[method], int(row.lowest_mean), int(row.clear_first), int(row.clear_second),
                     int(row.clear_third), int(row.unresolved), _format_number(row.mean_excess_mse)))
    _table(fig, ("Method", "Lowest mean", "Clear first", "Clear 2nd", "Clear 3rd", "Unresolved", "Excess MSE"),
           (.093, .349, .449, .547, .645, .771, .902), rows, top=.710, spacing=.038, size=7.7)
    _paragraph(fig, "Excess MSE averages the method's mean minus the lowest observed mean in the same setting.", .549, size=8.4)

    _label(fig, "Clear first places by dimension, training size and noise", .471)
    rows = []
    rank_table = data["rank_summary"]
    for stratum, label in (("d", "d"), ("n", "n"), ("sigma", "σ")):
        levels = rank_table.loc[rank_table.stratum.eq(stratum), "level"].unique()
        for level in sorted(levels, key=float):
            group = _rank_rows(rank_table, stratum, level)
            settings = int(group.settings.iloc[0])
            wins = tuple(map(int, group.clear_first))
            rows.append((f"{label} = {float(level):g}", settings, *wins, settings - sum(wins)))
    _table(fig, ("Setting group", "Settings", "Spline", "Forest", "Neural net", "No clear winner"),
           (.093, .365, .481, .592, .710, .901), rows, top=.434, spacing=.035, size=8.0)
    _paragraph(fig, "The three-method rank table uses setting-level decisions. It gives every setting one vote. "
               "The planned contrasts below report effect size and uncertainty on matched setting pairs.", .104, size=8.4)


def _padding(fig, summary):
    _title(fig, "Adding irrelevant coordinates")
    _paragraph(fig, "Each difference compares the same response signal, sample size, noise level and repeated "
               "data draws at two input dimensions. Positive changes indicate higher mean error at the larger "
               "dimension. The switching d = 3 to 5 comparison adds inactive coordinates to the same branches.", .846)
    _label(fig, "Matched padding effects across settings", .752)
    rows = []
    for contrast, label in PADDING.items():
        for method in METHODS:
            row = _contrast(summary, contrast, method)
            rows.append((label, METHOD_NAMES[method], *_estimate(row)))
    _table(fig, ("Embedding", "Method", "MSE change", "95% CI", "Relative change"),
           (.093, .294, .537, .736, .903), rows, top=.714, spacing=.034, left_columns=(0, 1))
    _label(fig, "Fixed relevance, d = 2 to 5, by training size", .342)
    n_levels = summary.loc[summary.stratum.eq("n"), "level"].unique()
    rows = [(f"n = {float(level):,.0f}", *(_delta(_contrast(summary, "padding_fixed_2_to_5", method, stratum="n",
                                                           level=level)) for method in METHODS))
            for level in sorted(n_levels, key=float)]
    _table(fig, ("Training size", "Spline Δ", "Forest Δ", "Neural net Δ"), (.093, .500, .703, .903), rows,
           top=.301, spacing=.035)
    _paragraph(fig, "Confidence intervals use shared repetition blocks so the precision reflects common draws "
               "across the embedded settings. The relative change divides the aggregate difference by the "
               "aggregate MSE at the smaller dimension.", .142, size=8.5)


def _switching(fig, summary):
    _title(fig, "Switching the response coordinate")
    _paragraph(fig, "Both layouts route on X₁ and have the same taper and sign reversal. On the right, the "
               "stable layout retains X₂ and the switching layout uses X₃. At d = 3 and d = 5 this changes the "
               "response coordinate while preserving independence from the routing variable inside each branch.", .846)
    _label(fig, "Switching minus stable relevance", .750)
    rows = []
    for contrast, d in CLEAN_SWITCH.items():
        for method in METHODS:
            rows.append((f"d = {d}", METHOD_NAMES[method], *_estimate(_contrast(summary, contrast, method))))
    _table(fig, ("Dimension", "Method", "MSE cost", "95% CI", "Relative cost"),
           (.093, .267, .522, .736, .903), rows, top=.711, spacing=.035, left_columns=(0, 1))
    smallest = [_contrast(summary, "switching_vs_stable_d5", method, stratum="n", level=100) for method in METHODS]
    largest = [_contrast(summary, "switching_vs_stable_d5", method, stratum="n", level=2000) for method in METHODS]
    if all(item is not None for item in (*smallest, *largest)):
        effects = [f"{_delta(first)} to {_delta(last)}" for first, last in zip(smallest, largest, strict=True)]
        _paragraph(fig, f"At d = 5, costs from n = 100 to 2,000 were {effects[0]} for spline, {effects[1]} for forest "
                   f"and {effects[2]} for neural net.", .477, size=8.1)

    _label(fig, "Paired difference of switching costs", .427)
    rows = []
    for contrast, d in CLEAN_SWITCH.items():
        for left, right, row in _method_combinations(summary, contrast):
            rows.append((f"d = {d}", f"{METHOD_NAMES[left]} − {METHOD_NAMES[right]}", _delta(row),
                         "—" if row is None else _effect_interval(row)))
    _table(fig, ("Dimension", "First method − second", "Cost difference", "95% CI"),
           (.093, .267, .657, .903), rows, top=.387, spacing=.033, left_columns=(0, 1))
    _paragraph(fig, "The lower table subtracts the second method's within-repetition switching cost from the "
               "first method's cost. Its interval accounts for the shared observations used by both methods and "
               "both layouts.", .139, size=8.5)


def _regional_contrasts(fig, summary):
    _title(fig, "Does the boundary drive the cost?")
    _paragraph(fig, "Conditional switching costs subtract error in the stable layout from error in the switching "
               "layout on the same test observations. The boundary band covers X₁ from 0.45 to 0.55. The pooled "
               "interior combines the remaining two regions before taking their mean loss.", .846)
    _label(fig, "Where the stable-to-switching MSE change occurred", .747)
    rows = []
    for contrast, d in CLEAN_SWITCH.items():
        for method in METHODS:
            effects = [_contrast(summary, contrast, method, metric=metric) for metric in
                       (*REGIONS, "pooled_interior", "boundary_minus_interior")]
            rows.append((f"d = {d}", METHOD_NAMES[method], *map(_delta, effects[:-1]), _compact_interval(effects[-1])))
    _table(fig, ("Dimension", "Method", "Left int.", "Right int.", "Boundary", "Pooled int.", "Band − int. [95% CI]"),
           (.093, .211, .382, .476, .572, .669, .903), rows, top=.710, spacing=.033, size=7.7, left_columns=(0, 1))
    _paragraph(fig, "Band − interior is the change in conditional switching cost between the boundary band and "
               "the pooled interior. A positive value indicates more cost per observation at the band.", .452, size=8.5)

    _label(fig, "Differences of regional switching costs between methods", .374)
    rows = []
    for contrast, d in CLEAN_SWITCH.items():
        match = {metric: {(a, b): row for a, b, row in _method_combinations(summary, contrast, metric)}
                 for metric in ("pooled_interior", "boundary")}
        for a, b in combinations(METHODS, 2):
            rows.append((f"d = {d}", f"{METHOD_NAMES[a]} − {METHOD_NAMES[b]}",
                         _compact_interval(match["pooled_interior"][a, b]), _compact_interval(match["boundary"][a, b])))
    _table(fig, ("Dimension", "First method − second", "Pooled interior Δ [95% CI]", "Boundary Δ [95% CI]"),
           (.093, .211, .663, .903), rows, top=.336, spacing=.032, size=7.7, left_columns=(0, 1))
    _paragraph(fig, "The saved contrast tables contain paired confidence intervals for every cell, including "
               "the boundary-minus-interior effects and the comparisons between methods.", .094, size=8.4)


def _regional_levels(fig, regional):
    _title(fig, "Regional noisy test errors")
    _paragraph(fig, "The table averages region-level mean MSE across the settings in each layout and dimension. "
               "Each group of three columns shows the left interior, right interior and boundary band, in that "
               "order. The fixed layout has no region-based response rule.", .846)
    _label(fig, "Mean MSE by layout, dimension and region", .748)
    groups = regional.groupby(["layout", "d", "method", "region"], sort=False).mean_mse.mean()
    coords = np.linspace(.354, .907, 9)
    for col, method in enumerate(METHODS):
        start = coords[col * 3] - .054
        end = coords[col * 3 + 2] + .005
        _rect(fig, start, .688, end - start, .020, TEAL_PALE)
        _text(fig, (start + end)/2, .698, METHOD_NAMES[method], size=8.0, weight="bold", ha="center")
    rows = []
    for layout in ("stable", "switching", "stable_two", "switching_two"):
        levels = sorted(regional.loc[regional.layout.eq(layout), "d"].unique())
        for d in levels:
            cells = [groups.get((layout, d, method, region), float("nan")) for method in METHODS for region in REGIONS]
            name = LAYOUTS[layout].replace(" relevance", "")
            rows.append((f"{name}, d = {d}", *(_format_number(value, 4) for value in cells)))
    _table(fig, ("Layout", *("Left", "Right", "Band") * 3), (.093, *coords), rows,
           top=.669, spacing=.034, size=7.4)

    _label(fig, "Average test support", .335)
    region_support = regional.loc[regional.method.eq(METHODS[0])].groupby("region")[["mean_test_count", "mean_test_share"]].mean()
    role = {"left_interior": "X₁ < 0.45", "right_interior": "X₁ > 0.55", "boundary": "0.45 ≤ X₁ ≤ 0.55"}
    rows = []
    for region in REGIONS:
        if region in region_support.index:
            value = region_support.loc[region]
            rows.append((region.replace("_", " ").capitalize(), role[region], f"{value.mean_test_count:,.1f}",
                         _percent(100 * value.mean_test_share)))
    _table(fig, ("Region", "Routing interval", "Mean test count", "Observed share"),
           (.093, .338, .678, .903), rows, top=.296, spacing=.036, left_columns=(0, 1))
    _paragraph(fig, "The expected shares are 45%, 45% and 10%. The saved regional_performance.csv reports "
               "the observed mean count, share, median loss and Monte Carlo SE for every setting and method.", .132, size=8.5)


def _layouts(fig, summary):
    _title(fig, "Shape and alternative layouts")
    _paragraph(fig, "In d = 2, X₁ routes the signal and enters the switching branch through h(2X₁ − 1). "
               "In the d = 5 two-coordinate switching layout, X₁ routes, X₂ and X₃ drive the left response, "
               "and X₄ and X₅ drive the right. Within a branch the two response terms are summed and divided by √2.", .846)
    _label(fig, "Switching versus the matched stable layout", .748)
    rows = []
    for contrast, label in SPECIAL_SWITCH.items():
        for method in METHODS:
            rows.append((label, METHOD_NAMES[method], *_estimate(_contrast(summary, contrast, method))))
    _table(fig, ("Case", "Method", "MSE cost", "95% CI", "Relative cost"),
           (.093, .314, .539, .738, .903), rows, top=.710, spacing=.034, size=7.8, left_columns=(0, 1))

    _label(fig, "Clean switching costs by original curve", .446)
    _text(fig, .505, .409, "d = 3", size=8.0, weight="bold", color=TEAL, ha="center")
    _text(fig, .809, .409, "d = 5", size=8.0, weight="bold", color=TEAL, ha="center")
    rows = []
    for shape, name in SHAPES.items():
        rows.append((name, *(_delta(_contrast(summary, contrast, method, stratum="shape", level=shape))
                             for contrast in CLEAN_SWITCH for method in METHODS)))
    _table(fig, ("Shape", *("Spline", "Forest", "Neural") * 2), (.093, .443, .536, .625, .717, .811, .903),
           rows, top=.380, spacing=.031, size=7.5)
    low = [_contrast(summary, "switching_vs_stable_d5", method, stratum="sigma", level="0.25") for method in METHODS]
    high = [_contrast(summary, "switching_vs_stable_d5", method, stratum="sigma", level="1.0") for method in METHODS]
    if all(item is not None for item in (*low, *high)):
        effects = [f"{_delta(first)} and {_delta(last)}" for first, last in zip(low, high, strict=True)]
        _paragraph(fig, f"At d = 5, costs at σ = 0.25 and 1 were {effects[0]} for spline, {effects[1]} for forest "
                   f"and {effects[2]} for neural net.", .143, size=8.1)
    _paragraph(fig, "Curve-specific effects average the matched training sizes and noise levels.", .083, size=8.4)


def _close(fig, data):
    _title(fig, "Interpretation and reproduction")
    _label(fig, "Ignoring extra coordinates and adapting to the switch", .828)
    summary = data["contrast_summary"]
    fixed = [_contrast(summary, "padding_fixed_2_to_5", method) for method in METHODS]
    if all(x is not None for x in fixed):
        best = min(zip(METHODS, fixed, strict=True), key=lambda pair: pair[1].mean_difference)
        worst = max(zip(METHODS, fixed, strict=True), key=lambda pair: pair[1].mean_difference)
        _paragraph(fig, f"For the identical fixed signal embedded from d = 2 to d = 5, {METHOD_NAMES[best[0]]} "
                   f"had the smallest mean change ({_delta(best[1])}) and {METHOD_NAMES[worst[0]]} had the largest "
                   f"({_delta(worst[1])}). The spline basis rule varies with dimension, as specified in advance.", .795)
    switch = [_contrast(summary, "switching_vs_stable_d5", method, metric="pooled_interior") for method in METHODS]
    if all(x is not None for x in switch):
        _paragraph(fig, f"At d = 5, the pooled-interior switching cost was {_delta(switch[0])} for spline, "
                   f"{_delta(switch[1])} for forest and {_delta(switch[2])} for the neural net. These effects "
                   "measure adaptation inside the regions separately from the effect in the boundary band.", .711)
    boundary = [_contrast(summary, "switching_vs_stable_d5", method, metric="boundary_minus_interior")
                for method in METHODS]
    if all(row is not None for row in boundary):
        larger = [METHOD_NAMES[method] for method, row in zip(METHODS, boundary, strict=True) if row.ci_low > 0]
        smaller = [METHOD_NAMES[method] for method, row in zip(METHODS, boundary, strict=True) if row.ci_high < 0]
        if larger and smaller:
            evidence = f"The band cost was greater for {', '.join(larger)} and smaller for {', '.join(smaller)}."
        elif larger:
            evidence = f"A higher band cost than pooled-interior cost was supported for {', '.join(larger)}."
        elif smaller:
            evidence = f"A lower band cost than pooled-interior cost was supported for {', '.join(smaller)}."
        else:
            evidence = "At d = 5, all band-minus-interior intervals included zero."
        _paragraph(fig, evidence, .646, size=8.5)

    _label(fig, "Spline effective degrees of freedom", .595)
    diag = data["spline_diagnostics"].query("stratum == 'd'").sort_values("level", key=lambda values: values.astype(float))
    rows = [(f"d = {float(row.level):g}", _format_number(row.mean_edf, 2), _format_number(row.median_edf, 2),
             _format_number(row.mean_basis_limit, 1), _percent(100 * row.near_basis_fraction))
            for row in diag.itertuples(index=False)]
    _table(fig, ("Dimension", "Mean EDF", "Median EDF", "Mean basis limit", "Near basis limit"),
           (.093, .376, .529, .713, .903), rows, top=.554, spacing=.035)
    _paragraph(fig, "Near the basis limit means EDF at least 90% of the nominal basis dimension. The full EDF "
               "diagnostics can be stratified by layout, curve, training size and noise.", .411, size=8.5)

    _label(fig, "Scope and exact replay", .359)
    failed = int(data["performance"].failed.sum())
    _paragraph(fig, "The findings apply to independent uniform inputs, Gaussian noise, the six branch shapes, "
               "and the three fixed estimator specifications. The two-dimensional switching contrast also changes "
               "the role of the routing variable. Regional results describe noisy test performance.", .325)
    _paragraph(fig, f"The final summaries contain {failed:,} failed method fits. The audit checks all settings and "
               "seeds, verifies the shared draws, and independently replays selected repetitions.", .240)
    if "extreme_count" in data["performance"]:
        extremes = int(data["performance"].extreme_count.sum())
        largest = data["performance"].maximum_mse.max()
        _paragraph(fig, f"Of all successful fits, {extremes:,} had MSE ≥ 10. The largest finite MSE was "
                   f"{_format_number(largest, 3)}.", .188, size=8.5)
    _paragraph(fig, "PROTOCOL.md defines the functions, estimators and inference. README.md documents the locked "
               "environment, resume commands, raw and aggregate outputs, paired audits and PDF rebuild. The saved "
               "data expose every scenario’s comparison and uncertainty.", .128)


def _group_page(fig, performance, outcomes, groups, heading, description):
    _title(fig, heading)
    _paragraph(fig, description, .846, size=8.7)
    starts = np.array((.256, .458, .660))
    value_cols = starts[:, None] + np.array((0, .065, .130))
    header_y = .789
    _text(fig, .905, header_y + .012, "Clear winner", size=7.3, weight="bold", ha="right")
    for method, cells in zip(METHODS, value_cols, strict=True):
        x = (cells[0] + cells[-1]) / 2
        _text(fig, x, header_y + .012, METHOD_NAMES[method], size=8.2, weight="bold", color=TEAL, ha="center")
        for cx, label in zip(cells, ("Mean", "Median", "MC SE"), strict=True):
            _text(fig, cx, header_y - .007, label, size=7.1, weight="bold", ha="center")
    _text(fig, .123, header_y - .007, "n", size=7.1, weight="bold", ha="right")
    _text(fig, .184, header_y - .007, "σ", size=7.1, weight="bold", ha="right")
    means = performance.set_index([*SETTING, "method"])
    winners = outcomes.set_index(list(SETTING))
    y = .761
    for shape, layout, d in groups:
        settings = outcomes.loc[outcomes["shape"].eq(shape) & outcomes.layout.eq(layout) & outcomes.d.eq(d)]
        _rect(fig, LEFT, y - .007, WIDE, .016, PALE)
        group_name = SHAPES[shape]
        if layout in ("stable_two", "switching_two"):
            group_name += " · " + LAYOUTS[layout]
        _text(fig, LEFT + .006, y + .0005, group_name, size=7.9, weight="bold")
        y -= .0165
        for n, sigma in settings.sort_values(["sigma", "n"])[["n", "sigma"]].itertuples(index=False, name=None):
            key = (shape, layout, d, n, sigma)
            record = winners.loc[key]
            _text(fig, .123, y, f"{n:,}", size=7.0, ha="right")
            _text(fig, .184, y, f"{sigma:g}", size=7.0, ha="right")
            for method, cells in zip(METHODS, value_cols, strict=True):
                fit = means.loc[(*key, method)]
                best = method == record.lowest_mean_method
                if best:
                    _rect(fig, cells[0] - .031, y - .0065, .062, .013, TEAL_PALE)
                for cx, value in zip(cells, (fit.mean_mse, fit.median_mse, fit.mcse), strict=True):
                    _text(fig, cx, y, _format_number(value), size=6.9, ha="center",
                          color=TEAL if best and cx == cells[0] else INK,
                          weight="bold" if best and cx == cells[0] else "normal")
            clear = record.winner in METHOD_NAMES
            outcome = METHOD_NAMES[record.winner] if clear else "Unresolved"
            _text(fig, .905, y, outcome, size=7.0, color=TEAL if clear else MUTED,
                  weight="bold" if clear else "normal", ha="right")
            _line(fig, LEFT, RIGHT, y - .0070)
            y -= .0155
        y -= .0055
    _paragraph(fig, "Teal backgrounds mark the lowest observed mean within each setting. The last column "
               "reports the simultaneous paired decision. MC SE is the Monte Carlo standard error.", .074, size=8.2)


def build_report(results, output):
    """Render the complete text-and-table PDF from the saved analysis tables."""
    results, output = Path(results), Path(output)
    data = {name: pd.read_csv(results / f"{name}.csv") for name in FILES}
    contrast = data["contrast_summary"]
    pages = [
        ("Study summary", _cover, (data,)),
        ("Experimental design", _design, ()),
        ("Primary comparison", _rankings, (data,)),
        ("Dimension effects", _padding, (contrast,)),
        ("Switching effects", _switching, (contrast,)),
        ("Conditional contrasts", _regional_contrasts, (contrast,)),
        ("Regional errors", _regional_levels, (data["regional_performance"],)),
        ("Shape and layout", _layouts, (contrast,)),
        ("Reproducibility", _close, (data,)),
    ]
    outcomes = data["scenario_outcomes"]
    performance = data["performance"]
    for layout in ("fixed", "stable", "switching"):
        for d in DIMENSIONS:
            relevant = outcomes.loc[outcomes.layout.eq(layout) & outcomes.d.eq(d)]
            if relevant.empty:
                continue
            groups = [(shape, layout, d) for shape in SHAPES if shape in set(relevant["shape"])]
            pages.append(("Setting-level results", _group_page, (performance, outcomes, groups,
                          f"{LAYOUTS[layout]}, d = {d}", "Noisy test MSE by original curve and training setting.")))
    two = outcomes.loc[outcomes.layout.isin(("stable_two", "switching_two"))]
    if not two.empty:
        groups = [(shape, layout, 5) for shape in SHAPES for layout in ("stable_two", "switching_two")
                  if ((two["shape"].eq(shape)) & (two.layout.eq(layout))).any()]
        pages.append(("Setting-level results", _group_page, (performance, outcomes, groups,
                      "Two-coordinate relevance, d = 5", "Noisy test MSE for the matched stable and switching layouts.")))

    output.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(PDF_STYLE), _pdf_file(output, "Regression with changing feature relevance") as pdf:
        for number, (section, draw, args) in enumerate(pages, 1):
            page = _page(number, section, draft=len(outcomes) != 348)
            draw(page, *args)
            pdf.savefig(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY / "results")
    parser.add_argument("--output", type=Path, default=STUDY / "report.pdf")
    args = parser.parse_args()
    build_report(args.results, args.output)


if __name__ == "__main__":
    main()
