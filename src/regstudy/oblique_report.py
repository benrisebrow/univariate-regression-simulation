"""Build the text-and-table report for the paired oblique-signal study."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from regstudy.multidim_report import METHODS, METHOD_NAMES, _percent, _table, _title
from regstudy.report import (
    INK, LEFT, MUTED, PAGE_SIZE, PALE, PDF_STYLE, RIGHT, TEAL, TEAL_PALE, WIDE,
    _effect_interval, _format_number, _heading, _label, _line, _paragraph, _pdf_file, _rect, _signed, _text,
)


STUDY = Path("followup/oblique-signals")
SHAPE_NAMES = {
    "kink": "Kink",
    "wave": "Wave",
    "ridge_sum": "Two-ridge sum",
    "radial_quadratic": "Radial quadratic",
}
SHAPE_FORMULAS = {
    "kink": "g(z) = |z₁ − 0.15|. Two ReLU hinges can exactly represent the raw signal.",
    "wave": "g(z) = sin(2πz₁). The nonlinear ridge varies along one latent coordinate.",
    "ridge_sum": "g(z) = tanh(5z₁) + 0.7 sin(2πz₂). Two orthogonal projections enter the signal.",
    "radial_quadratic": "g(z) = ∑ⱼ zⱼ². The radial control is evaluated in aligned coordinates.",
}
RIDGES = ("kink", "wave", "ridge_sum")
ORIENTATIONS = ("aligned", "oblique")
SETTING = ("shape", "orientation", "d", "n", "sigma")
FILES = (
    "performance", "scenario_outcomes", "rank_summary", "rotation_summary", "head_to_head_settings",
    "head_to_head_summary", "spline_equivalence", "spline_diagnostics",
)


def _page(number, section, *, draft=False):
    fig = Figure(figsize=PAGE_SIZE, facecolor="white")
    _line(fig, LEFT, RIGHT, .949)
    _text(fig, LEFT, .966, "OBLIQUE-SIGNAL REGRESSION SIMULATION", size=7.4, color=TEAL, weight="bold")
    _text(fig, RIGHT, .966, section.upper(), size=7.4, color=MUTED, ha="right")
    _line(fig, LEFT, RIGHT, .042)
    footer = "Development run" if draft else "Uniform-ball design · paired noisy test errors"
    _text(fig, LEFT, .027, footer, size=7.4, color=MUTED)
    _text(fig, RIGHT, .027, f"{number:02d}", size=7.4, color=MUTED, ha="right")
    return fig


def _stratum(table, stratum, level=None):
    rows = table.loc[table.stratum.eq(stratum)]
    if level is None:
        return rows
    if stratum in ("d", "n", "sigma"):
        return rows.loc[pd.to_numeric(rows.level).eq(float(level))]
    return rows.loc[rows.level.eq(level)]


def _rotation(table, method, *, other="", stratum="overall", level=None):
    rows = _stratum(table, stratum, level)
    selected = rows.loc[rows.method_a.eq(method) & rows.method_b.fillna("").eq(other)]
    if len(selected):
        return selected.iloc[0]
    if other:
        reverse = rows.loc[rows.method_a.eq(other) & rows.method_b.fillna("").eq(method)]
        if len(reverse):
            source = reverse.iloc[0]
            row = source.copy()
            row.mean_difference = -source.mean_difference
            row.ci_low, row.ci_high = -source.ci_high, -source.ci_low
            return row
    return None


def _difference(row):
    return "—" if row is None else _signed(row.mean_difference)


def _values(row):
    if row is None:
        return "—", "—", "—"
    if 0 < max(abs(row.ci_low), abs(row.ci_high)) < 5e-6:
        point = _scientific(row.mean_difference)
        interval = f"{_scientific(row.ci_low)} to {_scientific(row.ci_high)}"
    else:
        point, interval = _difference(row), _effect_interval(row)
    return point, interval, _percent(row.percent_change, signed=True)


def _interval_cell(row):
    if row is None:
        return "—"
    lower = _format_number(row.ci_low, 4).replace("-", "−")
    upper = _format_number(row.ci_high, 4).replace("-", "−")
    return f"{_difference(row)} [{lower}, {upper}]"


def _scientific(value):
    return f"{value:.2e}" if np.isfinite(value) else "—"


def _n_label(value):
    return f"n = {int(float(value)):,}"


def _overall_ranks(data):
    return _stratum(data["rank_summary"], "overall").set_index("method").loc[list(METHODS)]


def _cover(fig, data):
    _heading(fig, "Regression on oblique", .859, size=33)
    _heading(fig, "signals", .804, size=33)
    _paragraph(fig, "A paired rotation study of a joint thin-plate spline, random forest and standard ReLU "
               "network in two, three and five dimensions.", .739, width=76, size=12.4)
    outcomes = data["scenario_outcomes"]
    repeats = int(data["performance"].repetitions.max())
    _paragraph(fig, f"{len(outcomes)} settings · {repeats} repetitions per setting · 20,000 noisy test observations per pair.",
               .657, size=10.1, color=TEAL)
    _label(fig, "Executive summary", .596)
    ranks = _overall_ranks(data)
    wins = [int(ranks.loc[method, "clear_first"]) for method in METHODS]
    _paragraph(fig, f"The spline, forest and neural net recorded {wins[0]}, {wins[1]} and {wins[2]} clear first-place "
               f"finishes, respectively. {len(outcomes) - sum(wins)} settings had no clear winner.", .560)

    summary = data["rotation_summary"]
    effects = [_rotation(summary, method) for method in METHODS]
    if all(row is not None for row in effects):
        _paragraph(fig, f"Rotating the ridge coordinates changed average noisy test MSE by {_difference(effects[1])} "
                   f"for forest and {_difference(effects[2])} for the neural net. The spline's paired change was "
                   f"{_scientific(effects[0].mean_difference)}.", .495)

    ridge = outcomes.loc[outcomes["shape"].isin(RIDGES)]
    neural_wins = ridge.loc[ridge.winner.eq("neural_fixed")]
    if len(neural_wins):
        kink = int(neural_wins["shape"].eq("kink").sum())
        oblique = int(neural_wins.orientation.eq("oblique").sum())
        _paragraph(fig, f"The neural net clearly beat both competitors in {len(neural_wins)} ridge settings. "
                   f"{kink} used the kink signal and {oblique} used the oblique orientation.", .416)
    else:
        low = int(ridge.lowest_mean_method.eq("neural_fixed").sum())
        _paragraph(fig, f"The neural net had the lowest observed mean MSE in {low} ridge settings. Its clear "
                   "first-place count in the ridge comparison was zero.", .416)

    _label(fig, "Why the comparison is paired", .305)
    _paragraph(fig, "The aligned and oblique versions use identical realised responses, including the same "
               "noise. The predictors are related by a fixed orthogonal transformation. A positive orientation "
               "effect means higher test MSE after rotation.", .272)
    _paragraph(fig, "The hinge kink tests a signal two ReLUs can represent. The wave and two-ridge sum make "
               "approximation more demanding. The aligned radial quadratic checks a smooth signal suited to "
               "the spline basis.", .164)


def _design(fig):
    _title(fig, "Design and model specifications")
    _label(fig, "Matched covariate geometry", .832)
    _paragraph(fig, "Draw Z uniformly on the unit ball by normalising an independent Gaussian direction and "
               "multiplying by U raised to 1/d. In the aligned design, X = (Z + 1)/2. In the oblique design, "
               "X = (ZH + 1)/2 for a fixed symmetric Householder matrix H.", .802)
    _paragraph(fig, "The reflection sends the first axis to the dense unit diagonal. The latent signal is the "
               "same before and after reflection. It is centred and scaled to unit variance separately by "
               "shape and dimension under the ball law, then combined with the same Gaussian noise.", .731)
    _paragraph(fig, "All three methods receive all d coordinates. Training sizes are 500 and 2,000, with an "
               "extra d = 5 ridge comparison at 4,000. Noise σ is 0.25 or 1. Training and test streams are "
               "independent, and the test sample contains 20,000 new observations.", .660)

    _label(fig, "The three preregistered estimators", .564)
    _paragraph(fig, "Spline. The joint thin-plate regression spline uses orders 2, 2 and 3 and nominal basis "
               "limits of 36, 48 and 72 in d = 2, 3 and 5. Farthest-point training centres, Euclidean radial "
               "kernels and the full polynomial null space carry over from the multidimensional study.", .533)
    _paragraph(fig, "The GCV grid includes zero penalty, scaled half-step powers of ten from −12 to 4, and "
               "the polynomial limit. The largest penalty wins exact GCV ties. Forest. The original fit uses "
               "64 bootstrap trees, all available coordinates at each split and a minimum leaf size of three.", .462)
    _paragraph(fig, "Neural net. One 128-unit ReLU layer is followed by a scalar affine output. Full-batch Adam "
               "runs for 1,600 updates at learning rate 0.01 and zero weight decay with the inherited "
               "initialisation. The 80% training split provides 400, 1,600 or 3,200 training cases.", .391)
    _paragraph(fig, "The fixed endpoint predicts on test data. Held-out training observations supply only "
               "diagnostics. Training data alone determine fitted parameters, including the spline penalty.", .319)

    _label(fig, "Paired uncertainty", .238)
    _paragraph(fig, "Primary ranks use simultaneous 95% paired intervals over three method pairs per setting. "
               "Orientation contrasts use paired loss differences. Aggregate effects retain shared repetitions "
               "within dimension, training-size and noise cells and combine the variances of independent cells.", .206)
    _paragraph(fig, "The nominal 95% contrast intervals weight cells by their number of constituent settings "
               "and use Welch–Satterthwaite degrees of freedom. The effects concern the tested collection.", .121, size=8.5)


def _rankings(fig, data):
    _title(fig, "When did the neural net win?")
    _paragraph(fig, "A clear first place requires the lowest observed mean test MSE and paired intervals "
               "favouring that fit against both competitors. Later clear placements also require a single "
               "rank supported by the simultaneous intervals.", .846)
    _label(fig, "All primary placements", .748)
    rows = []
    for method, row in _overall_ranks(data).iterrows():
        rows.append((METHOD_NAMES[method], int(row.lowest_mean), int(row.clear_first), int(row.clear_second),
                     int(row.clear_third), int(row.unresolved), _format_number(row.mean_excess_mse)))
    _table(fig, ("Method", "Lowest mean", "Clear first", "Clear 2nd", "Clear 3rd", "Unresolved", "Excess MSE"),
           (.093, .349, .449, .547, .645, .771, .902), rows, top=.710, spacing=.038, size=7.7)
    _paragraph(fig, "Excess MSE averages the method’s mean error above each setting’s numerical minimum.", .551, size=8.4)

    _label(fig, "Neural net head-to-head on the same ridge settings", .489)
    head = _stratum(data["head_to_head_summary"], "ridge_overall")
    rows = []
    for orientation in ORIENTATIONS:
        for competitor in METHODS[:2]:
            selected = head.loc[head.orientation.eq(orientation) & head.method_b.eq(competitor)]
            if selected.empty:
                continue
            row = selected.iloc[0]
            rows.append((orientation.capitalize(), METHOD_NAMES[competitor], _difference(row), _effect_interval(row),
                         _percent(row.percent_change, signed=True), int(row.neural_supported),
                         int(row.competitor_supported), int(row.unresolved)))
    _table(fig, ("Orientation", "Opponent", "Neural Δ", "95% CI", "Relative Δ", "Neural lower", "Opp. lower", "Unresolved"),
           (.093, .196, .362, .552, .642, .736, .819, .904), rows, top=.448, spacing=.038, size=7.3,
           left_columns=(0, 1))
    _paragraph(fig, "Neural Δ subtracts the competing method’s error within the same repetition. Negative values "
               "favour the neural net. Relative Δ uses the opponent’s mean as the reference. The support counts "
               "use simultaneous intervals and the aggregate intervals preserve shared repetition blocks.", .231, size=8.6)
    ridge = data["scenario_outcomes"].loc[lambda outcomes: outcomes["shape"].isin(RIDGES)]
    counts = [[int(ridge.loc[ridge.orientation.eq(label), "winner"].eq(method).sum()) for method in METHODS]
              for label in ORIENTATIONS]
    aligned, oblique = (", ".join(map(str, values)) for values in counts)
    _paragraph(fig, f"The full ranking includes the radial control. Among ridges, the spline, forest and "
               f"neural net had {aligned} clear firsts in aligned coordinates and {oblique} after rotation.",
               .133, size=8.5)


def _rotation_page(fig, summary):
    _title(fig, "What changed after rotation?")
    _paragraph(fig, "Oblique minus aligned subtracts the two fitted losses on the same responses. Relative "
               "change divides the aggregate difference by the aligned mean test MSE. The radial quadratic "
               "is a separate aligned control.", .846)
    _label(fig, "Paired orientation differences", .746)
    rows = []
    for d in (None, 2, 3, 5):
        for method in METHODS:
            row = _rotation(summary, method, stratum="overall" if d is None else "d", level=d)
            if row is not None:
                rows.append(("All ridges" if d is None else f"d = {d}", METHOD_NAMES[method], *_values(row)))
    _table(fig, ("Group", "Method", "MSE change", "95% CI", "Relative change"),
           (.093, .243, .488, .735, .903), rows, top=.707, spacing=.025, size=7.7, left_columns=(0, 1))

    _label(fig, "Differences of the two methods’ orientation effects", .353)
    rows = []
    for left, right in combinations(METHODS, 2):
        row = _rotation(summary, left, other=right)
        if row is not None:
            rows.append((f"{METHOD_NAMES[left]} − {METHOD_NAMES[right]}", _difference(row), _effect_interval(row)))
    _table(fig, ("First method − second method", "Difference", "95% CI"),
           (.093, .641, .903), rows, top=.315, spacing=.036)
    _paragraph(fig, "In the lower table, the first method’s oblique-minus-aligned change is compared with the "
               "second method’s change. The calculation keeps the pairing across both methods and orientations.",
               .144, size=8.5)


def _cases(fig, data):
    _title(fig, "Signal shape and training size")
    _paragraph(fig, "Each ridge contributes matched aligned and oblique settings. The kink can be represented "
               "by two ReLU units. The wave and two-ridge sum test whether any gains persist with more demanding "
               "approximation.", .846)
    _label(fig, "Primary wins by shape and orientation", .745)
    outcomes = data["scenario_outcomes"]
    rows = []
    for shape in RIDGES:
        for orientation in ORIENTATIONS:
            selected = outcomes.loc[outcomes["shape"].eq(shape) & outcomes.orientation.eq(orientation)]
            if selected.empty:
                continue
            counts = [int(selected.winner.eq(method).sum()) for method in METHODS]
            rows.append((SHAPE_NAMES[shape], orientation.capitalize(), len(selected), *counts, len(selected) - sum(counts)))
    _table(fig, ("Shape", "Orientation", "Settings", "Spline", "Forest", "Neural net", "No clear winner"),
           (.093, .275, .452, .551, .652, .756, .903), rows, top=.705, spacing=.032, size=7.8, left_columns=(0, 1))

    _label(fig, "Orientation effect by shape, training size and noise", .463)
    summary = data["rotation_summary"]
    groups = [("shape", shape, SHAPE_NAMES[shape]) for shape in RIDGES]
    groups += [("n", n, _n_label(n)) for n in (500, 2000, 4000)]
    groups += [("sigma", sigma, f"σ = {sigma:g}") for sigma in (0.25, 1.0)]
    rows = []
    for stratum, level, label in groups:
        effects = [_rotation(summary, method, stratum=stratum, level=level) for method in METHODS]
        if any(row is not None for row in effects):
            rows.append((label, _difference(effects[0]), _interval_cell(effects[1]), _interval_cell(effects[2])))
    _table(fig, ("Group", "Spline Δ", "Forest Δ [95% CI]", "Neural Δ [95% CI]"),
           (.093, .375, .635, .903), rows, top=.423, spacing=.031, size=7.6)

    largest = outcomes.loc[outcomes.d.eq(5) & outcomes.n.eq(4000)]
    if not largest.empty:
        count = int(largest.winner.eq("neural_fixed").sum())
        head = data["head_to_head_settings"]
        selected = head.loc[head.d.eq(5) & head.n.eq(4000) & head.supported_decision.eq("neural")]
        forest = int(selected.method_b.eq("random_forest").sum())
        spline = int(selected.method_b.eq("smoothing_spline").sum())
        _paragraph(fig, f"The d = 5 extension at n = 4,000 yielded {count} clear neural firsts in "
                   f"{len(largest)} settings. The neural net had supported lower MSE against the forest in "
                   f"{forest} settings and against the spline in {spline}.", .128, size=8.5)
    _paragraph(fig, "Appendix tables identify the individual settings supporting each placement.", .072, size=8.4)


def _controls(fig, data):
    _title(fig, "Controls and reproducibility")
    _paragraph(fig, "The spline uses Euclidean distances and a full polynomial null space. These components "
               "are invariant as a model space to orthogonal changes of coordinates. Finite arithmetic can "
               "introduce small differences when the two fits are recomputed.", .846)
    _label(fig, "Spline rotation check on matched ridge repetitions", .746)
    equivalence = data["spline_equivalence"]
    rows = []
    diagnostic = pd.concat([_stratum(equivalence, "overall"), _stratum(equivalence, "d")], ignore_index=True)
    for row in diagnostic.itertuples(index=False):
        label = "All ridges" if row.stratum == "overall" else f"d = {int(float(row.level))}"
        rows.append((label, f"{row.paired:,}", _scientific(row.mean_abs_mse_difference),
                     _scientific(row.max_abs_mse_difference), int(row.above_tolerance)))
    _table(fig, ("Group", "Paired repetitions", "Mean |Δ|", "Maximum |Δ|", "Above tolerance"),
           (.093, .355, .530, .710, .903), rows, top=.705, spacing=.031, size=7.8)
    _paragraph(fig, "The tolerance is 10⁻⁸ times the larger of one and the aligned loss. The saved tables give "
               "normalised differences and any exceptions with their seeds.", .538, size=8.5)

    _label(fig, "Aligned radial quadratic control", .464)
    performances = data["performance"].loc[lambda rows: rows["shape"].eq("radial_quadratic")]
    averaged = performances.groupby(["d", "method"]).mean_mse.mean()
    rows = [(f"d = {d}", *(_format_number(averaged.get((d, method), np.nan)) for method in METHODS))
            for d in sorted(performances.d.unique())]
    _table(fig, ("Dimension", "Spline MSE", "Forest MSE", "Neural MSE"), (.093, .445, .680, .903), rows,
           top=.425, spacing=.036, size=8.0)
    _paragraph(fig, "The radial signal is smooth in every dimension. At d = 5 its quadratic form is in the "
               "order-three spline’s unpenalised polynomial space. At d = 2 and 3 the spline order is two.",
               .279, size=8.5)
    spline_diagnostics = _stratum(data["spline_diagnostics"], "overall")
    if not spline_diagnostics.empty:
        near = _percent(100 * spline_diagnostics.near_basis_fraction.iloc[0])
        _paragraph(fig, f"Across all settings, {near} of spline fits reached at least 90% of their basis limit.",
                   .233, size=8.4)

    failed = int(data["performance"].failed.sum())
    _label(fig, "Scope and exact replay", .194)
    _paragraph(fig, f"The saved summaries record {failed:,} failed method fits. The reported means use every "
               "finite successful loss. PROTOCOL.md fixes the geometry, estimators and statistical rules. "
               "README.md documents the locked run, paired replay checks and PDF rebuild.", .163, size=8.6)
    _paragraph(fig, "The inference concerns these fixed procedures and ball signals. A change of dimension "
               "also changes the latent marginal distribution and some model dimensions.", .082, size=8.4)


def _appendix(fig, data, shape):
    _title(fig, SHAPE_NAMES[shape])
    _paragraph(fig, SHAPE_FORMULAS[shape], .846, size=8.9)
    value_cols = np.array((.308, .484, .660))[:, None] + np.array((0, .058, .116))
    head = .787
    for method, cols in zip(METHODS, value_cols, strict=True):
        _text(fig, cols[1], head + .012, METHOD_NAMES[method], size=8.1, weight="bold", color=TEAL, ha="center")
        for x, label in zip(cols, ("Mean", "Median", "MC SE"), strict=True):
            _text(fig, x, head - .007, label, size=7.0, weight="bold", ha="center")
    _text(fig, .091, head - .007, "Orientation", size=7.1, weight="bold")
    _text(fig, .204, head - .007, "n", size=7.1, weight="bold", ha="right")
    _text(fig, .250, head - .007, "σ", size=7.1, weight="bold", ha="right")
    _text(fig, .905, head + .012, "Clear winner", size=7.4, weight="bold", ha="right")

    means = data["performance"].set_index([*SETTING, "method"])
    outcomes = data["scenario_outcomes"]
    relevant = outcomes.loc[outcomes["shape"].eq(shape)].sort_values(["d", "sigma", "n", "orientation"])
    y = .757
    for d, group in relevant.groupby("d", sort=True):
        _rect(fig, LEFT, y - .007, WIDE, .016, PALE)
        _text(fig, LEFT + .006, y, f"Dimension {d}", size=7.9, weight="bold")
        y -= .020
        for row in group.itertuples(index=False):
            _text(fig, .091, y, row.orientation.capitalize(), size=7.0)
            _text(fig, .204, y, f"{row.n:,}", size=7.0, ha="right")
            _text(fig, .250, y, f"{row.sigma:g}", size=7.0, ha="right")
            key = (shape, row.orientation, row.d, row.n, row.sigma)
            for method, cols in zip(METHODS, value_cols, strict=True):
                fit = means.loc[(*key, method)]
                best = method == row.lowest_mean_method
                if best:
                    _rect(fig, cols[0] - .027, y - .0065, .054, .013, TEAL_PALE)
                for x, value in zip(cols, (fit.mean_mse, fit.median_mse, fit.mcse), strict=True):
                    _text(fig, x, y, _format_number(value), size=6.8, ha="center",
                          color=TEAL if best and x == cols[0] else INK,
                          weight="bold" if best and x == cols[0] else "normal")
            clear = row.winner in METHOD_NAMES
            winner = METHOD_NAMES[row.winner] if clear else "Unresolved"
            _text(fig, .905, y, winner, size=7.1, color=TEAL if clear else MUTED,
                  weight="bold" if clear else "normal", ha="right")
            _line(fig, LEFT, RIGHT, y - .007)
            y -= .0175
        y -= .008
    _paragraph(fig, "Entries report fresh noisy test MSE. MC SE is the Monte Carlo standard error. Teal "
               "backgrounds indicate the lowest mean. The final column uses the simultaneous paired decision.",
               max(.075, y - .016), size=8.3)


def build_report(results, output):
    """Render the paired study PDF using the committed analysis tables."""
    results, output = Path(results), Path(output)
    data = {name: pd.read_csv(results / f"{name}.csv") for name in FILES}
    pages = [
        ("Study summary", _cover, (data,)),
        ("Methods", _design, ()),
        ("Primary comparison", _rankings, (data,)),
        ("Orientation effects", _rotation_page, (data["rotation_summary"],)),
        ("Case comparisons", _cases, (data,)),
        ("Controls and replay", _controls, (data,)),
    ]
    present = set(data["scenario_outcomes"]["shape"])
    pages += [("Setting-level results", _appendix, (data, shape)) for shape in SHAPE_NAMES if shape in present]
    draft = len(data["scenario_outcomes"]) != 96 or not data["performance"].repetitions.eq(100).all()
    output.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(PDF_STYLE), _pdf_file(output, "Regression on oblique signals") as pdf:
        for number, (section, draw, arguments) in enumerate(pages, 1):
            fig = _page(number, section, draft=draft)
            draw(fig, *arguments)
            pdf.savefig(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY / "results")
    parser.add_argument("--output", type=Path, default=STUDY / "report.pdf")
    args = parser.parse_args()
    build_report(args.results, args.output)


if __name__ == "__main__":
    main()
