"""Render the study report and the standalone representative-fit figure book."""

import argparse
import json
from pathlib import Path
from textwrap import fill

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from regstudy.design import MAIN_CONFIG, STREAMS, load_config
from regstudy.functions import FUNCTIONS
from regstudy.gallery import draw_gallery
from regstudy.simulate import regenerate_fit
from regstudy.types import METHOD_LABELS, NEURAL_METHODS, PRIMARY_METHODS


INK = "#152D43"
MUTED = "#496174"
FAINT = "#D7E1E8"
PALE = "#F1F6F9"
TRUTH = "#2F5271"
FIT = "#AE542F"
TEAL = "#13685E"
TEAL_PALE = "#E1F1EC"
PAGE_SIZE = (8.5, 11)
LEFT = 0.085
RIGHT = 0.915
WIDE = RIGHT - LEFT
METHOD_COLUMN = .143
PDF_STYLE = {"pdf.fonttype": 42, "savefig.dpi": 165, "font.family": "DejaVu Sans"}

SHORT_NAMES = {
    "linear": "Linear",
    "quadratic": "Quadratic",
    "cubic": "Cubic",
    "random_forest": "Random forest",
    "knn": "kNN",
    "local_linear": "Local linear",
    "isotonic": "Isotonic",
    "smoothing_spline": "Smoothing spline",
    "neural_early": "Neural early stop",
    "neural_fixed": "Neural fixed stop",
    "mean": "Sample mean",
}

TABLE_FILES = (
    "performance", "representative_fits", "rank_summary", "family_balanced",
    "neural_stopping", "neural_checkpoints", "regional_performance", "tuning_boundaries",
)


def _name(method):
    return SHORT_NAMES.get(method, METHOD_LABELS.get(method, method))


def _text(fig, x, y, value, *, size=9, color=INK, weight="normal", **kwargs):
    fig.text(x, y, value, fontsize=size, color=color, fontweight=weight, va="center", **kwargs)


def _line(fig, x1, x2, y, *, color=FAINT, width=0.6):
    fig.add_artist(Line2D((x1, x2), (y, y), transform=fig.transFigure, color=color, lw=width))


def _rect(fig, x, y, width, height, color):
    fig.add_artist(Rectangle((x, y), width, height, transform=fig.transFigure,
                             facecolor=color, edgecolor="none", zorder=-1))


def _page(number, section, *, draft=False):
    fig = Figure(figsize=PAGE_SIZE, facecolor="white")
    _line(fig, LEFT, RIGHT, .949)
    _text(fig, LEFT, .966, "UNIVARIATE REGRESSION SIMULATION", size=7.4, color=TEAL, weight="bold")
    _text(fig, RIGHT, .966, section.upper(), size=7.4, color=MUTED, ha="right")
    _line(fig, LEFT, RIGHT, .042)
    footer = "Development run" if draft else "Uniform design · paired out-of-sample prediction"
    _text(fig, LEFT, .027, footer, size=7.4, color=MUTED)
    _text(fig, RIGHT, .027, f"{number:02d}", size=7.4, color=MUTED, ha="right")
    return fig


def _heading(fig, title, y=.898, *, size=26):
    _text(fig, LEFT, y, title, size=size, weight="bold", fontfamily="DejaVu Serif")


def _paragraph(fig, text, y, *, width=97, size=9.2, color=MUTED, x=LEFT):
    for index, line in enumerate(fill(text, width=width, break_long_words=False, break_on_hyphens=False).splitlines()):
        _text(fig, x, y - index * .018, line, size=size, color=color)


def _label(fig, value, y, *, x=LEFT):
    _text(fig, x, y, value, size=11, weight="bold")


def _format_number(value, decimals=5):
    return f"{value:.{decimals}f}" if np.isfinite(value) else "—"


def _signed(value):
    return f"{value:+.5f}".replace("-", "−") if np.isfinite(value) else "—"


def _effect_interval(row):
    return f"{_signed(row.ci_low)} to {_signed(row.ci_high)}"


def _level_name(stratum, level):
    if stratum == "n":
        return f"n = {int(float(level))}"
    if stratum == "sigma":
        return f"σ = {float(level):g}"
    return str(level)


def _top_count_sentence(counts, denominator):
    if counts.empty:
        return f"All {denominator} scenarios had no clear winner."
    highest = counts.max()
    leaders = counts[counts == highest].index
    if len(leaders) == 1:
        name = _name(leaders[0])
        ending = "finish" if highest == 1 else "finishes"
        return f"{name} had the most clear first-place {ending} ({highest} of {denominator} scenarios)."
    if len(leaders) <= 3:
        names = " and ".join(map(_name, leaders))
        return f"{names} shared the highest clear-win count (each {highest} of {denominator})."
    return f"{len(leaders)} methods shared the highest clear-win count (each {highest} of {denominator})."


def _cover(fig, data, test_size, *, neural_budget=False):
    if neural_budget:
        _heading(fig, "Expanded neural budget", .861, size=32)
        _heading(fig, "in univariate regression", .805, size=32)
        description = ("A fully paired repeat with 128 hidden units and 1,600 Adam updates, "
                       "using the original training and test draws.")
    else:
        _heading(fig, "Prediction in univariate", .861, size=32)
        _heading(fig, "regression", .805, size=32)
        description = ("A paired Monte Carlo comparison across smooth, discontinuous, multiscale and "
                       "spatially heterogeneous regression functions.")
    _paragraph(fig, description, .745, width=74, size=13)

    performance = data["performance"]
    representatives = data["representative_fits"]
    counts = representatives.loc[representatives.clear_winner, "method"].value_counts()
    card_values = (len(performance.function.unique()), len(PRIMARY_METHODS), len(representatives),
                   int(performance.repetitions.max()))
    for i, (value, label) in enumerate(zip(card_values, ("functions", "primary methods", "scenarios",
                                                       "repetitions / scenario"))):
        x = LEFT + i * WIDE / 4
        _rect(fig, x, .611, WIDE / 4 - .010, .068, PALE)
        _text(fig, x + .011, .650, f"{value:,}", size=19, color=TEAL, weight="bold")
        _text(fig, x + .011, .626, label, size=7.5, color=MUTED)

    _label(fig, "Executive summary", .545)
    _paragraph(fig, _top_count_sentence(counts, len(representatives)), .514)
    unresolved = len(representatives) - int(representatives.clear_winner.sum())
    _paragraph(fig, f"{unresolved} of {len(representatives)} scenarios had no clear winner. "
               f"Every method predicted the same {test_size:,} independently generated noisy test responses "
               "within each repetition.", .474)
    difference = data["neural_stopping"].query("stratum == 'overall'").iloc[0]
    _paragraph(fig, f"The neural early-minus-fixed mean test MSE was {_signed(difference.mean_difference)} "
               f"(95% CI {_effect_interval(difference)}), averaging equally across scenarios.", .418)
    magnitude = data["rank_summary"].query("stratum == 'overall'").sort_values("mean_excess_mse").iloc[0]
    _paragraph(fig, f"{_name(magnitude.method)} had the smallest average excess MSE "
               f"({_format_number(magnitude.mean_excess_mse)}) relative to the numerical leader in each scenario.",
               .368)

    _label(fig, "Reading the report", .303)
    _paragraph(fig, "The design and gallery precede one-page function profiles. The final pages compare clear "
               "placements, relative error across settings, and the two neural stopping rules.", .272)
    _paragraph(fig, "A clear win requires simultaneous paired mean differences below zero against all nine "
               "other primary methods in the same scenario.", .213)


def _design(fig, performance, tuning_boundaries, test_size, *, neural_budget=False):
    _heading(fig, "Simulation design")
    _label(fig, "Data and estimand", .833)
    levels_n = ", ".join(str(n) for n in sorted(performance.n.unique()))
    levels_sigma = ", ".join(f"{sigma:g}" for sigma in sorted(performance.sigma.unique()))
    _paragraph(fig, f"The training covariates follow Uniform[0, 1]. Responses follow Y = f(X) + ε, with "
               f"independent Gaussian noise of standard deviation σ. The sample sizes are {levels_n}, "
               f"and the noise levels are {levels_sigma}.", .802)
    _paragraph(fig, f"The signal has population mean zero and variance one except for the zero constant. "
               f"The primary measure is mean squared prediction error against {test_size:,} new noisy responses. "
               "Methods share the training sample and the fresh test responses in each repetition.", .731)

    _label(fig, "Fitting and tuning", .657)
    _paragraph(fig, "Least squares fits degrees 1–3. A fixed 64-tree forest and increasing isotonic regression "
               "use the entire training sample. Shuffled five-fold CV selects kNN neighbourhood size and "
               "local-linear bandwidth. The cubic smoothing spline uses generalized cross-validation.", .626)
    if neural_budget:
        neural_design = ("Both ReLU predictions use one 1,600-step Adam trajectory with a 128-unit hidden layer. "
                         "The original 80% training split and 20% validation split are reused. The expanded patience "
                         "is 160 steps. The sample mean is a diagnostic baseline.")
    else:
        neural_design = ("Both ReLU predictions come from one 160-epoch Adam trajectory with a 24-unit hidden "
                         "layer, fitted to 80% of training observations. The other 20% selects the early checkpoint. "
                         "The fixed rule uses the final epoch. A training-sample mean is a diagnostic baseline.")
    _paragraph(fig, neural_design, .555)
    _paragraph(fig, "All model decisions use training observations only. The protocol records exact function "
               "definitions, tuning grids, settings and random-number streams.", .484)

    _label(fig, "Paired inference and figures", .412)
    _paragraph(fig, "Each scenario has 45 paired primary-method comparisons. Two-sided paired t intervals use "
               "a Bonferroni correction to give 95% simultaneous coverage within a scenario.", .381)
    _paragraph(fig, "The best supported rank is one plus the number of methods established to be better. "
               "The worst supported rank is ten minus the number established to be worse. A clear placement requires a "
               "single supported rank. Incomplete paired repetitions are excluded from rank inference.", .329)
    _paragraph(fig, "Each panel uses the primary method with the lowest mean MSE and the repetition closest to "
               "its median. Curves on a profile share a vertical scale. The tables use the random test sets "
               "and show Monte Carlo standard errors.", .258)
    _paragraph(fig, "The confidence intervals quantify variation across independent simulation repetitions under "
               "the specified data-generating scenarios.", .173)
    tuned = tuning_boundaries.query("stratum == 'overall'").set_index("method")
    if {"knn", "local_linear", "smoothing_spline"}.issubset(tuned.index):
        knn = tuned.loc["knn"]
        local = tuned.loc["local_linear"]
        spline = tuned.loc["smoothing_spline"]
        _paragraph(fig, f"The lower and upper candidate endpoints were selected in "
                   f"{knn.lower_fraction:.1%} and {knn.upper_fraction:.1%} of kNN fits, and in "
                   f"{local.lower_fraction:.1%} and {local.upper_fraction:.1%} of local-linear fits. "
                   f"Spline GCV selected the linear limit in {spline.linear_limit_fraction:.1%} of fits.", .108)


def _gallery(fig):
    _heading(fig, "Regression functions")
    _paragraph(fig, "Population-standardised truth on [0, 1]. Vertical ranges vary by panel.", .854)
    draw_gallery(fig, bounds=(LEFT, .155, RIGHT, .804))
    _paragraph(fig, "Weierstrass-type curves use a finite sum of 11 cosine terms. The heterogeneous functions "
               "combine deliberately joined regions or superpose a smooth trend and a rough component.", .098)


def _figure_rows(representatives, config, *, neural_budget=False):
    if neural_budget:
        from regstudy.neural_budget_run import regenerate_budget_fit

    curves = {}
    for slug, rows in representatives.groupby("function", sort=False):
        function = FUNCTIONS[slug]
        x = np.linspace(0., 1., function.plot_points)
        truth = function(x)
        by_setting = {}
        for row in rows.itertuples(index=False):
            fit_options = {"config": config}
            if all(hasattr(row, f"{stream}_seed") for stream in STREAMS):
                fit_options["seeds"] = {stream: int(getattr(row, f"{stream}_seed")) for stream in STREAMS}
            refit = regenerate_fit
            if neural_budget and row.method in NEURAL_METHODS:
                refit = regenerate_budget_fit
                fit_options.setdefault("seeds", None)
            fit = refit(slug, row.n, row.sigma, row.repetition, row.method, **fit_options)
            if fit.status != "ok" or fit.predict is None:
                raise ValueError(f"Unable to refit {slug}, n={row.n}, σ={row.sigma}, "
                                 f"repetition {row.repetition}, {row.method}: {fit.detail}")
            by_setting[row.n, row.sigma] = (row.method, bool(row.clear_winner), fit.predict(x))
        curves[slug] = (x, truth, by_setting)
    return curves


def _fit_panels(fig, curves, levels, regions, *, bottom, row_height=.167, axes_height=.100):
    x, truth, predictions = curves
    ns, sigmas = levels
    ymin = min(float(truth.min()), *(float(item[2].min()) for item in predictions.values()))
    ymax = max(float(truth.max()), *(float(item[2].max()) for item in predictions.values()))
    horizontal_gap = .037
    panel_width = (WIDE - horizontal_gap * (len(ns) - 1)) / len(ns)
    scale = max(ymax - ymin, .15)
    for row_index, sigma in enumerate(sigmas):
        panel_y = bottom + (len(sigmas) - row_index - 1) * row_height
        for column_index, n in enumerate(ns):
            method, clear, prediction = predictions[n, sigma]
            panel_x = LEFT + column_index * (panel_width + horizontal_gap)
            label_y = panel_y + axes_height
            _text(fig, panel_x, label_y + .044, f"n = {n:,}   σ = {sigma:g}", size=8.3, weight="bold")
            _text(fig, panel_x, label_y + .029, _name(method), size=7.7, weight="bold")
            _text(fig, panel_x, label_y + .015, "Clear winner" if clear else "Lowest mean · no clear winner",
                  size=6.5, color=TEAL if clear else MUTED)
            ax = fig.add_axes((panel_x, panel_y, panel_width, axes_height))
            for _, _, boundary in regions[:-1]:
                ax.axvline(boundary, color=FAINT, lw=.65, ls=":", zorder=1)
            ax.plot(x, truth, color=TRUTH, lw=.78, rasterized=True)
            ax.plot(x, prediction, color=FIT, lw=.95, rasterized=True)
            ax.set(xlim=(0, 1), ylim=(ymin - .085 * scale, ymax + .085 * scale), xticks=(0, .5, 1))
            ax.set_xticklabels(("0", "0.5", "1"))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.grid(axis="y", color=PALE, lw=.7)
            ax.set_axisbelow(True)
            ax.tick_params(colors=MUTED, labelsize=6.3, length=2, pad=1.7, labelleft=True)
            ax.spines[["top", "right"]].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set(color=FAINT, linewidth=.7)


def _legend(fig, y):
    for x, color, label in ((LEFT, TRUTH, "True regression"), (LEFT + .163, FIT, "Representative fitted curve")):
        _line(fig, x, x + .022, y, color=color, width=1.5)
        _text(fig, x + .028, y, label, size=7.5, color=MUTED)


def _performance_table(fig, performance, representatives, settings):
    _label(fig, "Noisy test MSE", .460)
    _text(fig, RIGHT, .460, "Mean ± Monte Carlo SE", size=7.6, color=MUTED, ha="right")
    mean_table = performance.set_index(["method", "n", "sigma"])
    best = representatives.set_index(["n", "sigma"])
    value_width = (WIDE - METHOD_COLUMN) / len(settings)
    _rect(fig, LEFT, .423, WIDE, .023, PALE)
    _text(fig, LEFT + .006, .434, "Method", size=7.3, weight="bold")
    for col, (n, sigma) in enumerate(settings):
        center = LEFT + METHOD_COLUMN + (col + .5) * value_width
        _text(fig, center, .437, f"n = {n:,}", size=7.2, weight="bold", ha="center")
        _text(fig, center, .428, f"σ = {sigma:g}", size=6.5, color=MUTED, ha="center")
    for i, method in enumerate((*PRIMARY_METHODS, "mean")):
        y = .414 - i * .0168
        _line(fig, LEFT, RIGHT, y - .0083)
        baseline = method == "mean"
        _text(fig, LEFT + .006, y, _name(method), size=7.25, color=MUTED if baseline else INK)
        for col, (n, sigma) in enumerate(settings):
            item = mean_table.loc[method, n, sigma]
            highlight = best.loc[n, sigma].method == method
            start = LEFT + METHOD_COLUMN + col * value_width
            if highlight:
                _rect(fig, start, y - .008, value_width, .016, TEAL_PALE)
                if bool(best.loc[n, sigma].clear_winner):
                    fig.add_artist(Rectangle((start + .001, y - .0073), value_width - .002, .0146,
                                             transform=fig.transFigure, fill=False, edgecolor=TEAL, lw=.65))
            value = f"{_format_number(item.mean_mse)} ± {_format_number(item.mcse)}"
            _text(fig, start + .51 * value_width, y, value,
                  size=6.7 if len(settings) >= 5 else 7.2, color=TEAL if highlight else INK,
                  weight="bold" if highlight else "normal", ha="center")
    _text(fig, LEFT, .228, "Teal shows the lowest primary-method mean. A border marks a clear winner. "
          "The sample mean is a baseline.", size=7.2, color=MUTED)


def _function_interpretation(representatives):
    numerical = representatives.method.value_counts()
    winner = numerical.index[0]
    total = len(representatives)
    count = int(numerical.iloc[0])
    setting = "scenario" if total == 1 else "scenarios"
    sentence = f"{_name(winner)} had the lowest mean in {count} of {total} {setting}."
    tied = numerical[numerical == count]
    if len(tied) == 2:
        a, b = map(_name, tied.index)
        sentence = f"{a} and {b} each had the lowest mean in {count} of {total} {setting}."
    elif len(tied) > 2:
        sentence = f"{len(numerical)} methods led at least one setting by mean test MSE."
    wins = representatives.loc[representatives.clear_winner, "method"].value_counts()
    if wins.empty:
        return f"{sentence} The comparisons yielded no clear winner in any setting."
    if len(wins) == 1:
        return f"{sentence} {_name(wins.index[0])} earned the only clear first-place finishes ({wins.iloc[0]})."
    if len(wins) <= 3:
        confirmed = ", ".join(f"{_name(key)} ({number})" for key, number in wins.items())
        return f"{sentence} Clear winners were {confirmed}."
    return f"{sentence} There were {wins.sum()} clear wins across {len(wins)} methods."


def _regional_leaders(regional):
    scenario = ["function", "n", "sigma"]
    eligible = regional.loc[regional.method.isin(PRIMARY_METHODS) & regional.mean_mse.notna()]
    ordered = eligible.sort_values(["mean_mse", "method"])
    return ordered.groupby([*scenario, "region"], sort=False).method.first()


def _regional_leader_counts(leaders):
    distinct = leaders.groupby(level=["function", "n", "sigma"]).nunique()
    return int((distinct > 1).sum()), len(distinct)


def _regional_table(fig, regional, representatives, settings, regions):
    if regional.empty:
        return
    _text(fig, LEFT, .150, "Regional diagnostics", size=8.7, weight="bold")
    _text(fig, LEFT, .134, "Mean MSE of the method selected for each panel, on each constituent region.",
          size=7.1, color=MUTED)
    means = regional.set_index(["region", "method", "n", "sigma"])
    best = representatives.set_index(["n", "sigma"])
    for index, (region, left, right) in enumerate(regions):
        y = .116 - index * .016
        name = region.replace("_", " ").capitalize()
        _text(fig, LEFT + .006, y, f"{name} ({left:g}–{right:g})", size=7.0)
        _line(fig, LEFT, RIGHT, y - .007)
        for col, (n, sigma) in enumerate(settings):
            method = best.loc[n, sigma].method
            start = LEFT + METHOD_COLUMN
            spacing = (WIDE - METHOD_COLUMN) / len(settings)
            row = means.loc[region, method, n, sigma]
            _text(fig, start + (col + .5) * spacing, y, _format_number(row.mean_mse, 4), size=7.3, ha="center")
    changed, total = _regional_leader_counts(_regional_leaders(regional))
    _text(fig, LEFT, .059, f"Numerical regional leaders differed across regions in {changed} of {total} scenarios.",
          size=7.2, color=MUTED)


def _function_page(fig, slug, tables, curves):
    function = FUNCTIONS[slug]
    _heading(fig, function.name, size=22 if len(function.name) > 35 else 25)
    description = function.description
    _paragraph(fig, description, .857, width=104, size=8.6)
    _legend(fig, .822)
    performance, representatives, regional = tables
    ns = sorted(representatives.n.unique())
    sigmas = sorted(representatives.sigma.unique())
    settings = [(n, sigma) for sigma in sigmas for n in ns]
    _fit_panels(fig, curves, (ns, sigmas), function.regions, bottom=.486 + (2 - len(sigmas)) * .081)
    _performance_table(fig, performance, representatives, settings)
    _paragraph(fig, _function_interpretation(representatives), .193, width=102, size=8.0)
    _regional_table(fig, regional, representatives, settings, function.regions)


def _representative_page(fig, slug, representatives, curves):
    function = FUNCTIONS[slug]
    _heading(fig, function.name, size=22 if len(function.name) > 35 else 25)
    _legend(fig, .849)
    ns = sorted(representatives.n.unique())
    sigmas = sorted(representatives.sigma.unique())
    _fit_panels(fig, curves, (ns, sigmas), function.regions, bottom=.343, row_height=.247, axes_height=.163)
    _paragraph(fig, "The chosen repetition has test MSE closest to the numerical leader’s median. "
               "Clear winner status comes from simultaneous paired comparisons within the scenario.", .250)


def _ranking_page(fig, rank_summary, representatives, *, spline_corrected=False):
    _heading(fig, "Clear placements")
    overall = rank_summary.query("stratum == 'overall'").set_index("method").loc[list(PRIMARY_METHODS)]
    unresolved = len(representatives) - int(representatives.clear_winner.sum())
    _paragraph(fig, f"The ten primary methods competed in {len(representatives)} scenarios. "
               f"{unresolved} scenarios had no clear first-place finish. Each method’s row includes one "
               "placement or unresolved designation per scenario.", .849)
    _label(fig, "Scenario counts by supported rank", .771)
    rank_fields = ("clear_first", "clear_second", "clear_third", "clear_fourth", "clear_fifth", "clear_sixth",
                   "clear_seventh", "clear_eighth", "clear_ninth", "clear_tenth")
    centers = np.linspace(.294, .784, 10)
    _rect(fig, LEFT, .710, WIDE, .032, PALE)
    _text(fig, LEFT + .007, .726, "Method", size=8, weight="bold")
    for i, x in enumerate(centers, 1):
        _text(fig, x, .726, str(i), size=8, weight="bold", ha="center")
    _text(fig, .865, .726, "Unresolved", size=7.5, weight="bold", ha="center")
    for index, (method, row) in enumerate(overall.iterrows()):
        y = .695 - index * .029
        _line(fig, LEFT, RIGHT, y - .014)
        _text(fig, LEFT + .007, y, _name(method), size=8.5)
        for x, field in zip(centers, rank_fields):
            value = int(row[field])
            if field == "clear_first" and value:
                _rect(fig, x - .017, y - .012, .034, .024, TEAL_PALE)
            _text(fig, x, y, str(value), size=8.1, color=INK if value else MUTED, ha="center")
        _text(fig, .865, y, str(int(row.unresolved)), size=8.1, color=MUTED, ha="center")

    _label(fig, "Magnitude relative to the numerical leader", .355)
    _paragraph(fig, "Each scenario contributes its method’s mean test MSE minus the lowest observed mean, "
               "and its relative percentage excess. The values below average those differences across scenarios.", .325)
    for section, methods in enumerate((list(PRIMARY_METHODS[:5]), list(PRIMARY_METHODS[5:]))):
        left = LEFT + .417 * section
        _rect(fig, left, .260, .400, .027, PALE)
        for x, title in ((left + .007, "Method"), (left + .264, "Excess MSE"), (left + .386, "Excess %")):
            _text(fig, x, .273, title, size=7.6, weight="bold", ha="left" if x == left + .007 else "right")
        for i, method in enumerate(methods):
            y = .244 - i * .025
            row = overall.loc[method]
            _line(fig, left, left + .400, y - .012)
            _text(fig, left + .007, y, _name(method), size=8)
            _text(fig, left + .264, y, _format_number(row.mean_excess_mse), size=8, ha="right")
            _text(fig, left + .386, y, f"{100 * (row.mean_ratio_to_best - 1):.1f}%", size=8, ha="right")

    if spline_corrected:
        sample_sizes = rank_summary.query("stratum == 'n'").copy()
        sample_sizes["size"] = sample_sizes.level.astype(int)
        smallest, second = sorted(sample_sizes["size"].unique())[:2]
        at_smallest = sample_sizes.loc[sample_sizes["size"].eq(smallest)].set_index("method")
        spline = at_smallest.loc["smoothing_spline", "mean_excess_mse"]
        local = at_smallest.loc["local_linear", "mean_excess_mse"]
        spline_wins = int(overall.loc["smoothing_spline", "clear_first"])
        spline_small_wins = int(at_smallest.loc["smoothing_spline", "clear_first"])
        _paragraph(fig, f"The spline recorded {spline_wins - spline_small_wins} of its {spline_wins} clear "
                   f"firsts at n ≥ {second:,}. At n = {smallest:,}, rare large spline losses raised its "
                   f"average excess MSE to {spline:.3f}. Local linear averaged {local:.3f} excess MSE "
                   "at the same sample size.", .105, size=8.6)


def _stratified_page(fig, rank_summary, family_balanced):
    _heading(fig, "Performance across settings")
    _paragraph(fig, "Cells show the mean percentage excess in test MSE versus the lowest observed mean in each "
               "scenario. Darker cells indicate higher relative error. See rank_summary.csv for paired placements "
               "within each sample size, noise level and function family.", .850)
    levels = list(rank_summary.loc[rank_summary.stratum.isin(("n", "sigma", "family")),
                                   ["stratum", "level"]].drop_duplicates().itertuples(index=False, name=None))
    stratum_order = {"n": 0, "sigma": 1, "family": 2}
    levels.sort(key=lambda item: (stratum_order[item[0]],
                                  float(item[1]) if item[0] != "family" else str(item[1])))
    indexed = rank_summary.set_index(["stratum", "level", "method"])
    cell_width = (WIDE - .168) / len(levels)
    cmap = mpl.colormaps["YlGnBu"]
    maximum_excess = max(indexed.mean_ratio_to_best.max() - 1, .001)
    for col, (stratum, level) in enumerate(levels):
        x = LEFT + .168 + col * cell_width
        _rect(fig, x, .730, cell_width - .001, .044, PALE)
        if stratum == "family":
            title = str(level).replace(" ", "\n")
            if str(level).lower() == "heterogeneous":
                title = "Hetero-\ngeneous"
            elif len(str(level)) > 12 and " " not in str(level):
                title = str(level)[:6] + "-\n" + str(level)[6:]
        else:
            title = _level_name(stratum, level)
        _text(fig, x + .5 * cell_width, .752, title, size=6.6, color=MUTED, ha="center")
    for row_index, method in enumerate(PRIMARY_METHODS):
        y = .714 - row_index * .0255
        _text(fig, LEFT + .006, y, _name(method), size=8)
        _line(fig, LEFT, RIGHT, y - .012)
        for col, (stratum, level) in enumerate(levels):
            excess = max(0., indexed.loc[stratum, level, method].mean_ratio_to_best - 1.)
            x = LEFT + .168 + col * cell_width
            rgba = cmap(.07 + .54 * np.sqrt(excess / maximum_excess))
            _rect(fig, x, y - .011, cell_width - .001, .022, rgba)
            _text(fig, x + .5 * cell_width, y, f"{100 * excess:.1f}", size=7.1, ha="center")

    _label(fig, "Equal weight for each function family", .428)
    _paragraph(fig, "Each family first averages its own scenarios. The table then averages those family results "
               "with equal weights, so families with more functions have the same influence as smaller families.", .397)
    balanced = family_balanced.set_index("method")
    coordinates = (.090, .385, .500, .630, .760, .900)
    headings = ("Method", "Excess MSE", "Excess %", "Clear first %", "Clear second %", "Unresolved %")
    _rect(fig, LEFT, .329, WIDE, .030, PALE)
    for index, (x, title) in enumerate(zip(coordinates, headings)):
        _text(fig, x, .343, title, size=7.9, weight="bold", ha="left" if index == 0 else "right")
    for index, method in enumerate(PRIMARY_METHODS):
        row = balanced.loc[method]
        y = .313 - index * .023
        _line(fig, LEFT, RIGHT, y - .011)
        values = (_name(method), _format_number(row.mean_excess_mse), f"{100*(row.mean_ratio_to_best-1):.1f}",
                  f"{100*row.clear_first_rate:.1f}", f"{100*row.clear_second_rate:.1f}",
                  f"{100*row.unresolved_rate:.1f}")
        for column_index, (x, value) in enumerate(zip(coordinates, values)):
            _text(fig, x, y, value, size=8.0, ha="left" if column_index == 0 else "right")


def _neural_page(fig, neural, checkpoints):
    _heading(fig, "Neural stopping rules")
    _paragraph(fig, "The paired difference is early-stop MSE minus fixed-stop MSE on the same test responses. "
               "Negative differences favour early stopping. Both predictions use checkpoints from one "
               "training trajectory.", .850)
    overall = neural.query("stratum == 'overall'").iloc[0]
    _rect(fig, LEFT, .725, WIDE, .063, TEAL_PALE)
    _text(fig, LEFT + .013, .765, f"{_signed(overall.mean_difference)} MSE", size=16, weight="bold", color=TEAL)
    _text(fig, LEFT + .013, .742, f"Overall paired mean difference · 95% CI {_effect_interval(overall)}",
          size=8.4, color=MUTED)

    _label(fig, "Effects and clear paired preferences", .677)
    coords = (.090, .345, .592, .688, .779, .904)
    labels = ("Setting", "Mean difference", "95% CI", "Early", "Fixed", "Unresolved")
    _rect(fig, LEFT, .624, WIDE, .028, PALE)
    for column, (x, label) in enumerate(zip(coords, labels)):
        _text(fig, x, .638, label, size=7.7, weight="bold", ha="left" if column == 0 else "right")
    for index, row in enumerate(neural.itertuples(index=False)):
        y = .607 - index * .027
        values = (_level_name(row.stratum, row.level), _signed(row.mean_difference), _effect_interval(row),
                  str(row.early_clear), str(row.fixed_clear), str(row.unresolved))
        _line(fig, LEFT, RIGHT, y - .013)
        for column, (x, value) in enumerate(zip(coords, values)):
            _text(fig, x, y, value, size=8.1, ha="left" if column == 0 else "right")

    family_rows = neural.query("stratum == 'family'")
    early = family_rows.loc[family_rows.ci_high < 0, "level"].tolist()
    fixed = family_rows.loc[family_rows.ci_low > 0, "level"].tolist()
    size_rows = neural.query("stratum == 'n'").sort_values("level", key=lambda values: values.astype(float))
    if len(fixed) == len(family_rows):
        text = f"The family intervals favoured fixed stopping in all {len(fixed)} families."
        if len(size_rows) > 1:
            first, last = size_rows.iloc[0], size_rows.iloc[-1]
            text += (f" The early-minus-fixed gap was {_signed(first.mean_difference)} at {_level_name('n', first.level)}"
                     f" and {_signed(last.mean_difference)} at {_level_name('n', last.level)}.")
        _paragraph(fig, text, .235, size=8.6)
    elif early or fixed:
        statements = []
        if early:
            statements.append("Family intervals favoured early stopping for " + ", ".join(early) + ".")
        if fixed:
            statements.append("Family intervals favoured fixed stopping for " + ", ".join(fixed) + ".")
        _paragraph(fig, " ".join(statements), .235, size=8.6)
    else:
        _paragraph(fig, "The family-level intervals all included zero.", .235, size=8.6)
    _paragraph(fig, "The aggregate intervals weight scenarios equally, use their independent Monte Carlo "
               "variances and apply a Welch–Satterthwaite t approximation. Group intervals are descriptive. "
               "Clear preference counts use the 45-pair simultaneous intervals within each scenario.", .165)
    checkpoint = checkpoints.query("stratum == 'overall'").iloc[0]
    _paragraph(fig, f"The median selected early epoch was {checkpoint.median_early_epoch:g} "
               f"(middle half {checkpoint.q25_early_epoch:g}–{checkpoint.q75_early_epoch:g}). The stopping rule "
               f"triggered in {checkpoint.patience_triggers:,} of {checkpoint.trajectories:,} trajectories. "
               f"Both rules selected the same checkpoint in {checkpoint.same_checkpoint:,} trajectories.", .094,
               size=8.6)


def _close(fig, data, config_label, *, spline_corrected=False, neural_budget=False):
    _heading(fig, "Conclusions and reproduction")
    reps = data["representative_fits"]
    ranked = data["rank_summary"].query("stratum == 'overall'").sort_values("mean_excess_mse")
    balanced = data["family_balanced"].sort_values("mean_excess_mse")
    winner = ranked.iloc[0]
    balanced_winner = balanced.iloc[0]
    _label(fig, "What the study found", .833)
    _paragraph(fig, f"Across these scenarios, {_name(winner.method)} had the smallest average excess test MSE "
               f"({_format_number(winner.mean_excess_mse)}). With equal family weights, "
               f"{_name(balanced_winner.method)} had the smallest average excess "
               f"({_format_number(balanced_winner.mean_excess_mse)}).", .801)
    significant = int(reps.clear_winner.sum())
    shortest = int(reps.n.min())
    noisiest = float(reps.sigma.max())
    small_and_noisy = reps.query("n == @shortest and sigma == @noisiest")
    unresolved = int((~small_and_noisy.clear_winner).sum())
    _paragraph(fig, f"The paired intervals supported clear first place in {significant} of {len(reps)} scenarios. "
               f"At n = {shortest} and σ = {noisiest:g}, {unresolved} of {len(small_and_noisy)} "
               "scenarios had no clear winner.", .731)

    hetero = data["rank_summary"].query("stratum == 'family' and level == 'Heterogeneous'")
    if not hetero.empty:
        polynomial = hetero.loc[hetero.method.isin(("linear", "quadratic", "cubic"))]
        flexible = hetero.loc[~hetero.method.isin(("linear", "quadratic", "cubic"))]
        poly_best = polynomial.sort_values("mean_excess_mse").iloc[0]
        flexible_best = flexible.sort_values("mean_excess_mse").iloc[0]
        _paragraph(fig, f"For the heterogeneous family, {_name(flexible_best.method)} had the smallest mean "
                   f"excess among flexible methods ({_format_number(flexible_best.mean_excess_mse)}). "
                   f"{_name(poly_best.method)} led the polynomials ({_format_number(poly_best.mean_excess_mse)}).", .678)
    leaders = _regional_leaders(data["regional_performance"])
    changed, diagnostic_scenarios = _regional_leader_counts(leaders)
    if diagnostic_scenarios:
        text = (f"The numerical leader varied across regions in {changed} of {diagnostic_scenarios} "
                "scenarios with regional diagnostics.")
        hybrid = leaders.reset_index().query("function == 'linear_to_rough' and n >= 500")
        rough_leaders = hybrid.loc[hybrid.region.eq("rough"), "method"].unique()
        linear_leaders = hybrid.loc[hybrid.region.eq("linear"), "method"].unique()
        if len(rough_leaders) == 1 and 0 < len(linear_leaders) <= 2 and rough_leaders[0] not in linear_leaders:
            text += (f" At n ≥ 500 in the linear-to-rough hybrid, {_name(rough_leaders[0])} led the rough half, "
                     f"and {' or '.join(map(_name, linear_leaders))} led the linear half.")
        _paragraph(fig, text + " These regional comparisons are descriptive.", .607)

    _label(fig, "Scope and limitations", .520)
    failures = int(data["performance"].failed.sum())
    _paragraph(fig, "The scope covers one-dimensional uniform designs with homoskedastic Gaussian noise. "
               "Results depend on the chosen signals and fitting specifications. The simultaneous intervals "
               "address multiplicity within each scenario.", .488)
    _paragraph(fig, f"Results include {failures:,} failed method fits. The recorded repetitions and seeds allow "
               "the diagnostic data and representative predictions to be regenerated.", .417)

    _label(fig, "Reproducibility", .345)
    if neural_budget:
        reproduction = (f"The repeat uses {config_label}. The follow-up protocol specifies both networks and the "
                        "paired replay. Its README gives the workflow, and the companion report analyses the width "
                        "and duration contrasts.")
    else:
        reproduction = (f"This report uses {config_label}. PROTOCOL.md gives the frozen specifications and README.md "
                        "gives the locked install, test, resume, analysis, figure and report commands.")
    _paragraph(fig, reproduction, .313)
    _paragraph(fig, "The repository includes repetition-level losses, aggregated performance, simultaneous "
               "paired comparisons, uncertainty-aware ranks, regional diagnostics and the selected repetition "
               "for each plotted fit.", .244)
    _paragraph(fig, "The input functions include the canonical Donoho–Johnstone Blocks, Doppler, HeaviSine and "
               "Bumps examples. Reference details and exact parameter values appear in PROTOCOL.md.", .173)
    if neural_budget:
        _paragraph(fig, "The classical and sample-mean losses are the verified original rows. All neural losses "
                   "use the same original noisy test responses. The two expanded procedures share the original "
                   "neural split and one expanded training trajectory.", .111, size=8.8)
    elif spline_corrected:
        _paragraph(fig, "Near-coincident training knots exposed cancellation in spline GCV. Independent high-precision "
                   "checks validated the numerical correction. Every spline fit was recalculated from its original data "
                   "streams using the precommitted objective, λ grid and GCV rule.", .111, size=8.8)


def _pdf_file(path, title):
    return PdfPages(path, metadata={"Title": title, "Author": "Univariate Regression Simulation Study",
                                    "Creator": "regstudy", "CreationDate": None, "ModDate": None})


def build_report(results, figures, output, *, config=None, figures_only=False, neural_budget=False):
    """Render from the saved analysis tables and refit only the cited repetitions."""
    results, figures, output = Path(results), Path(figures), Path(output)
    config = Path(config) if config is not None else MAIN_CONFIG
    configuration = load_config(config)
    table_names = ("representative_fits",) if figures_only else TABLE_FILES
    data = {name: pd.read_csv(results / f"{name}.csv") for name in table_names}
    draft = config.name != "main.json"
    manifest_path = results / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if manifest is not None and neural_budget != ("original_raw_sha256" in manifest):
        raise ValueError("The selected neural budget does not match the results manifest")
    spline_corrected = bool(manifest and manifest.get("spline_correction")) and not draft
    figures.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    representative_path = figures / "representative-fits.pdf"
    representatives = data["representative_fits"]
    curves = _figure_rows(representatives, configuration, neural_budget=neural_budget)
    function_order = [slug for slug in FUNCTIONS if slug in curves]

    with mpl.rc_context(PDF_STYLE):
        figure_title = "Expanded neural study · representative fits" if neural_budget else "Representative regression fits"
        figure_section = "Expanded budget · representative fits" if neural_budget else "Representative fits"
        with _pdf_file(representative_path, figure_title) as figure_pdf:
            for number, slug in enumerate(function_order, 1):
                fig = _page(number, figure_section, draft=draft)
                _representative_page(fig, slug, representatives.query("function == @slug"), curves[slug])
                figure_pdf.savefig(fig)
        if figures_only:
            return
        title = "Expanded neural budget in univariate regression" if neural_budget else "Prediction in univariate regression"
        with _pdf_file(output, title) as pdf:
            cover = _page(1, "Study summary", draft=draft)
            _cover(cover, data, configuration.test_size, neural_budget=neural_budget)
            pdf.savefig(cover)
            design = _page(2, "Study design", draft=draft)
            _design(design, data["performance"], data["tuning_boundaries"], configuration.test_size,
                    neural_budget=neural_budget)
            pdf.savefig(design)
            gallery = _page(3, "Truth gallery", draft=draft)
            _gallery(gallery)
            pdf.savefig(gallery)

            number = 4
            for slug in function_order:
                fig = _page(number, FUNCTIONS[slug].family, draft=draft)
                tables = [data[name].loc[data[name].function.eq(slug)] for name in
                          ("performance", "representative_fits", "regional_performance")]
                _function_page(fig, slug, tables, curves[slug])
                pdf.savefig(fig)
                number += 1

            fig = _page(number, "Overall comparison", draft=draft)
            _ranking_page(fig, data["rank_summary"], representatives, spline_corrected=spline_corrected)
            pdf.savefig(fig)
            fig = _page(number + 1, "Stratified comparison", draft=draft)
            _stratified_page(fig, data["rank_summary"], data["family_balanced"])
            pdf.savefig(fig)
            fig = _page(number + 2, "Neural comparison", draft=draft)
            _neural_page(fig, data["neural_stopping"], data["neural_checkpoints"])
            pdf.savefig(fig)
            fig = _page(number + 3, "Reproducibility", draft=draft)
            _close(fig, data, config.as_posix(), spline_corrected=spline_corrected, neural_budget=neural_budget)
            pdf.savefig(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--output", type=Path, default=Path("report/regression-simulation.pdf"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--neural-budget", action="store_true", help="Render the expanded neural repeat")
    args = parser.parse_args()
    build_report(args.results, args.figures, args.output, config=args.config, figures_only=args.figures_only,
                 neural_budget=args.neural_budget)


if __name__ == "__main__":
    main()
