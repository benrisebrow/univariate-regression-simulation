"""Render the paired neural-budget supplement from the follow-up result tables."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

from regstudy.report import (
    FAINT, FIT, INK, LEFT, MUTED, PALE, PDF_STYLE, RIGHT, TEAL, TEAL_PALE, WIDE,
    _effect_interval, _format_number, _heading, _label, _level_name, _line, _name,
    _page, _paragraph, _pdf_file, _rect, _signed, _text,
)
from regstudy.types import PRIMARY_METHODS


FOLLOWUP = Path("followup/neural-budget")
FACTORIAL = {
    "narrow_long_vs_narrow_short": "Extra updates at width 24",
    "wide_short_vs_narrow_short": "Extra width at 160 updates",
    "wide_long_vs_wide_short": "Extra updates at width 128",
    "wide_long_vs_narrow_long": "Extra width at 1,600 updates",
    "width_budget_interaction": "Width × update interaction",
    "wide_long_vs_narrow_short": "Both changes, fixed endpoints",
}
FIXED_REPLACEMENT = "wide_long_vs_narrow_short"
EARLY_REPLACEMENT = "wide_early_vs_narrow_early"
WIDE_STOPPING = "wide_early_vs_wide_long"
CLASSICAL_COMPARATORS = ("smoothing_spline", "local_linear", "random_forest")
NEURAL_IDS = ("neural_early", "neural_fixed")
WIDE_NAMES = {"neural_early": "Expanded early", "neural_fixed": "Expanded fixed"}


def _format_percent(value):
    return f"{value:+.1f}%".replace("-", "−") if np.isfinite(value) else "—"


def _overall(summary, contrast):
    return summary.loc[summary.stratum.eq("overall") & summary.contrast.eq(contrast)].iloc[0]


def _values(row):
    return (_signed(row.mean_difference), _effect_interval(row), str(int(row.negative_clear)),
            str(int(row.positive_clear)), str(int(row.unresolved)))


def _table(fig, headings, coordinates, rows, *, top, spacing=.033, size=8.1):
    _rect(fig, LEFT, top - .015, WIDE, .030, PALE)
    for col, (x, heading) in enumerate(zip(coordinates, headings, strict=True)):
        _text(fig, x, top, heading, size=size, weight="bold", ha="left" if col == 0 else "right")
    for index, row in enumerate(rows, 1):
        y = top - spacing * index
        _line(fig, LEFT, RIGHT, y - .5 * spacing, color=FAINT)
        for col, (x, value) in enumerate(zip(coordinates, row, strict=True)):
            _text(fig, x, y, value, size=size, ha="left" if col == 0 else "right")


def _overall_rank(ranks):
    return ranks.loc[ranks.stratum.eq("overall")].set_index("method")


def _cover(fig, data):
    _heading(fig, "A larger neural budget", .860, size=34)
    _paragraph(fig, "A paired follow-up to the univariate regression study. The data and classical fits are "
               "shared with the original experiment.", .793, width=73, size=12.5)

    fixed = _overall(data["budget_summary"], FIXED_REPLACEMENT)
    early = _overall(data["budget_summary"], EARLY_REPLACEMENT)
    stopping = _overall(data["budget_summary"], WIDE_STOPPING)
    for index, (value, label) in enumerate((("128", "hidden units"), ("1,600", "Adam updates"),
                                           (f"{fixed.scenarios:,}", "paired scenarios"))):
        x = LEFT + index * WIDE / 3
        _rect(fig, x, .645, WIDE / 3 - .012, .085, TEAL_PALE)
        _text(fig, x + .014, .697, value, size=22, color=TEAL, weight="bold")
        _text(fig, x + .014, .668, label, size=8.2, color=MUTED)

    _label(fig, "Effect of expanding the budget", .574)
    _paragraph(fig, f"Expanded fixed stopping changed mean noisy test MSE by {_signed(fixed.mean_difference)} "
               f"({_format_percent(fixed.percent_change)} relative to original fixed stopping, "
               f"95% CI {_effect_interval(fixed)} MSE).", .542)
    _paragraph(fig, f"Expanded early stopping changed mean test MSE by {_signed(early.mean_difference)} "
               f"({_format_percent(early.percent_change)} relative to original early stopping, "
               f"95% CI {_effect_interval(early)} MSE).", .479)

    ranks = _overall_rank(data["rank_summary"])
    spline = ranks.loc["smoothing_spline", "clear_first"]
    earlies = ranks.loc["neural_early", "clear_first"]
    fixeds = ranks.loc["neural_fixed", "clear_first"]
    _label(fig, "Effect on the ten-method comparison", .410)
    _paragraph(fig, f"Expanded early and expanded fixed had {earlies} and {fixeds} clear first-place finishes, "
               f"respectively. The spline had {spline}. These counts use the 45 primary-method paired "
               "comparisons within each scenario.", .378)
    _paragraph(fig, f"On the shared expanded trajectory, early minus fixed stopping averaged "
               f"{_signed(stopping.mean_difference)} MSE (95% CI {_effect_interval(stopping)}).", .305)
    local = _overall(data["budget_summary"], "wide_long_vs_local_linear")
    _paragraph(fig, f"Expanded fixed minus local linear averaged {_signed(local.mean_difference)} MSE. "
               f"Local linear had lower MSE in {local.positive_clear} supported head-to-head scenarios.", .257)

    _label(fig, "How to read the effects", .203)
    _paragraph(fig, "Every change is the new procedure minus its named reference on the same test responses. "
               "Negative MSE differences favour the first procedure. The focused contrasts and the new "
               "primary ranking use separate simultaneous comparison families.", .171)


def _design(fig, manifest):
    _heading(fig, "Capacity and update budget")
    _paragraph(fig, "A single hidden ReLU layer predicts a scalar from one rescaled covariate. The 80/20 split "
               "is exactly the original split for each repetition, with validation reserved for selection and "
               "diagnostics. Every method shares 20,000 noisy test responses per repetition. The test data "
               "and eight classical results are exact replays.", .846)
    _label(fig, "What was varied", .752)
    rows = (
        ("Hidden units", "24", "128"), ("Trainable parameters", "73", "385"),
        ("Fixed endpoint (full-batch updates)", "160", "1,600"),
        ("Early stopping patience (updates)", "20", "160"),
        ("Minimum validation improvement", "0.0001", "0.0001"),
        ("Hidden-unit updates at final endpoint", "3,840", "204,800"),
    )
    _table(fig, ("Quantity", "Original", "Expanded"), (.093, .695, .900), rows, top=.715, spacing=.034)
    _paragraph(fig, "The endpoint work proxy increases by 53.3× when width and training duration both expand. "
               "This counts hidden-unit updates. Actual cost also depends on the training size and the compiled "
               "one-dimensional ReLU implementation.", .466)
    seconds = manifest.get("elapsed_seconds")
    if seconds is not None:
        workers = manifest.get("workers")
        worker_text = f" on {int(workers)} workers" if workers is not None else ""
        batches = manifest.get("batches_replayed_in_final_invocation")
        total = manifest.get("batches_total")
        if batches is not None and total is not None and batches < total:
            timing = f"The final invocation replayed {batches:,} of {total:,} batches"
            timing += f" in {float(seconds)/60:.1f} minutes{worker_text}."
        else:
            timing = f"The complete simulation replay took {float(seconds)/60:.1f} minutes{worker_text}."
        _paragraph(fig, timing + " Replay includes both neural trajectories, data regeneration and test evaluation. "
                   "The fixed and early predictions share the wide trajectory.", .405)

    _label(fig, "Controlled comparisons", .318)
    _paragraph(fig, "All variants use full-batch Adam, a constant learning rate of 0.01 and zero weight decay. "
               "Changing width changes the number of initialization draws and rescales the output weights "
               "according to the pre-specified rule.", .287)
    _paragraph(fig, "The fixed-checkpoint factorial uses widths 24 and 128 at 160 and 1,600 updates. The "
               "expanded stopping comparison instead isolates checkpoint selection within one wide update "
               "trajectory. The comparison with original early stopping combines width, horizon and patience.", .206)
    _paragraph(fig, "The nominal cost measure treats the original and expanded fixed endpoints as one trajectory "
               "each. The follow-up ran the full trajectories for early and fixed predictions alike.", .128)


def _factorial(fig, summary):
    _heading(fig, "Width and duration effects")
    _paragraph(fig, "The paired fixed-checkpoint grid crosses two widths with two update budgets. Effects use "
               "the same train and test observations. The interaction compares the extra-update effect at 128 "
               "units with the extra-update effect at 24 units. A positive interaction reflects a larger "
               "MSE change from extra updates at width 128.", .846)
    _label(fig, "Mean test MSE across matched scenarios", .747)
    narrow = _overall(summary, "narrow_long_vs_narrow_short")
    wide = _overall(summary, FIXED_REPLACEMENT)
    wide_short = _overall(summary, "wide_short_vs_narrow_short")
    cells = (("24 hidden units", narrow.mean_reference_mse, narrow.mean_reference_mse + narrow.mean_difference),
             ("128 hidden units", wide_short.mean_reference_mse + wide_short.mean_difference,
              wide.mean_reference_mse + wide.mean_difference))
    rows = [(label, _format_number(first), _format_number(last)) for label, first, last in cells]
    _table(fig, ("Width", "160 updates", "1,600 updates"), (.093, .687, .900), rows, top=.707, spacing=.036)

    _label(fig, "Paired differences and 95% intervals", .582)
    records = [(label, _overall(summary, contrast)) for contrast, label in FACTORIAL.items()]
    ax = fig.add_axes((.436, .250, .268, .280))
    ax.axvline(0, color=FAINT, lw=1.3, zorder=1)
    for index, (label, row) in enumerate(records):
        y = len(records) - index - 1
        if np.isfinite(row.ci_low) and np.isfinite(row.ci_high):
            color = TEAL if row.ci_high < 0 else FIT if row.ci_low > 0 else MUTED
            ax.plot([row.ci_low, row.ci_high], [y, y], color=color, lw=1.3)
            ax.scatter([row.mean_difference], [y], color=color, s=16, zorder=3)
        figure_y = .250 + .280 * (y + .5) / len(records)
        _text(fig, LEFT + .006, figure_y, label, size=8.0)
        _text(fig, RIGHT - .004, figure_y, _effect_interval(row), size=8.0, ha="right")
    ax.set(ylim=(-.5, len(records)-.5), yticks=[])
    ax.tick_params(axis="x", labelsize=7.3, colors=MUTED, length=2)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set(color=FAINT)
    _text(fig, .570, .215, "Test MSE difference", size=7.6, color=MUTED, ha="center")
    _text(fig, RIGHT - .004, .550, "95% CI", size=7.7, color=MUTED, weight="bold", ha="right")

    width = _overall(summary, "wide_short_vs_narrow_short")
    _paragraph(fig, f"At the short budget, extra width changed mean MSE by {_signed(width.mean_difference)}. "
               f"Extra updates at width 24 changed it by {_signed(narrow.mean_difference)}. The grid uses "
               "the specified width-scaled initialisation.", .154)
    _paragraph(fig, "The marginal intervals average scenarios equally. Per-scenario directional decisions use "
               "the 14-contrast simultaneous intervals in budget_scenarios.csv.", .094, size=8.4)


def _training_paths(fig, paths, summary):
    _heading(fig, "Optimisation diagnostics")
    _paragraph(fig, "Both widths ran to update 1,600. These checkpoints show mean training and validation "
               "loss over the same simulated datasets. Independent noisy test MSE governs the prediction "
               "comparisons on the other pages.", .846)
    _label(fig, "Training and validation checkpoints", .747)
    palette = {24: MUTED, 128: TEAL}
    overall = paths.loc[paths.stratum.eq("overall")]
    ax = fig.add_axes((.164, .420, .728, .264))
    for width, rows in overall.groupby("width", sort=True):
        rows = rows.sort_values("epoch")
        for role, linestyle in (("training", "-"), ("validation", "--")):
            ax.plot(rows.epoch, rows[f"mean_{role}_mse"], linestyle=linestyle, color=palette[width],
                    marker="o", ms=3.5, lw=1.4, label=f"{width} units, {role}")
    ax.set_xscale("log")
    ax.set_xticks((160, 400, 800, 1600), ("160", "400", "800", "1,600"))
    ax.minorticks_off()
    ax.set_xlabel("Full-batch Adam updates", fontsize=8.4, color=MUTED, labelpad=6)
    ax.set_ylabel("Mean MSE", fontsize=8.4, color=MUTED, labelpad=8)
    ax.tick_params(labelsize=7.8, colors=MUTED, length=2)
    ax.grid(axis="y", color=FAINT, lw=.7)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set(color=FAINT, linewidth=.7)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, 1.033), ncol=4, frameon=False,
                  fontsize=7.4, labelcolor=INK, columnspacing=1.5)

    _label(fig, "Change in validation MSE from update 160 to 1,600", .323)
    rows = []
    for (stratum, level), group in paths.loc[paths.stratum.isin(("overall", "n"))].groupby(
        ["stratum", "level"], sort=False,
    ):
        validation = group.pivot(index="width", columns="epoch", values="mean_validation_mse")
        change = validation[1600] - validation[160]
        rows.append((_level_name(stratum, level), _signed(change.loc[24]), _signed(change.loc[128])))
    _table(fig, ("Setting", "24 hidden units", "128 hidden units"), (.093, .694, .900), rows,
           top=.285, spacing=.032)
    small = paths.loc[paths.stratum.eq("n") & paths.width.eq(128)].copy()
    small["level"] = small.level.astype(int)
    if not small.empty:
        size = small.level.min()
        wide = small.loc[small.level.eq(size)].sort_values("epoch")
        best = wide.loc[wide.mean_validation_mse.idxmin()]
        last = wide.iloc[-1]
        effect = summary.loc[summary.stratum.eq("n") & summary.level.eq(str(size))
                             & summary.contrast.eq("wide_long_vs_wide_short")].iloc[0]
        _paragraph(fig, f"At n = {size}, wide validation MSE reached {_format_number(best.mean_validation_mse, 4)} "
                   f"at update {best.epoch:,} among the recorded checkpoints and ended at "
                   f"{_format_number(last.mean_validation_mse, 4)}. Wide long minus wide short test MSE was "
                   f"{_signed(effect.mean_difference)} (95% CI {_effect_interval(effect)}).", .105, size=8.4)


def _stratified(fig, summary):
    _heading(fig, "Where the budget mattered")
    _paragraph(fig, "Each entry compares expanded against original neural test MSE for the same stopping-rule "
               "label. Negative differences favour the expanded network. The early-stopping comparison "
               "combines a wider network, more updates and greater patience.", .846)
    selected = summary.loc[summary.contrast.isin((FIXED_REPLACEMENT, EARLY_REPLACEMENT))]
    fixed = selected.loc[selected.contrast.eq(FIXED_REPLACEMENT)].set_index(["stratum", "level"])
    early = selected.loc[selected.contrast.eq(EARLY_REPLACEMENT)].set_index(["stratum", "level"])
    _text(fig, .316, .741, "Expanded fixed − original fixed", size=8.5, color=TEAL, weight="bold")
    _text(fig, .630, .741, "Expanded early − original early", size=8.5, color=TEAL, weight="bold")
    rows = []
    for (stratum, level), row in fixed.iterrows():
        early_row = early.loc[stratum, level]
        rows.append((_level_name(stratum, level), _signed(row.mean_difference), _effect_interval(row),
                     _signed(early_row.mean_difference), _effect_interval(early_row)))
    _table(fig, ("Setting", "Mean Δ", "95% CI", "Mean Δ", "95% CI"),
           (.093, .402, .609, .718, .900), rows, top=.707, spacing=.035)

    sizes = fixed.reset_index().query("stratum == 'n'").sort_values("level", key=lambda x: x.astype(float))
    if len(sizes) > 1:
        first, last = sizes.iloc[0], sizes.iloc[-1]
        _paragraph(fig, f"For fixed stopping the mean MSE change was {_signed(first.mean_difference)} at "
                   f"{_level_name('n', first.level)} and {_signed(last.mean_difference)} at {_level_name('n', last.level)}.", .232)
    families = fixed.reset_index().query("stratum == 'family'")
    if not families.empty:
        most = families.loc[families.mean_difference.idxmin()]
        least = families.loc[families.mean_difference.idxmax()]
        _paragraph(fig, f"The fixed-stopping mean change ranged from {_signed(most.mean_difference)} MSE "
                   f"for {str(most.level).lower()} signals to {_signed(least.mean_difference)} for "
                   f"{str(least.level).lower()} signals.", .176)
    _paragraph(fig, "Each group weights scenarios equally. The 95% intervals combine independent scenario "
               "variances and use Welch–Satterthwaite degrees of freedom for Monte Carlo uncertainty.",
               .099, size=8.5)


def _rankings(fig, new, old):
    _heading(fig, "The ten-method ranking")
    _paragraph(fig, "The two expanded neural fits replace the original neural fits. Eight classical methods enter "
               "with their original test losses. Clear placements use simultaneous paired comparisons across "
               "45 method pairs in each scenario.", .846)
    _label(fig, "Clear placements before and after expanding the budget", .748)
    old_ranks = _overall_rank(old)
    new_ranks = _overall_rank(new)
    rows = []
    for method in PRIMARY_METHODS:
        row = new_ranks.loc[method]
        before = old_ranks.loc[method]
        rows.append((WIDE_NAMES.get(method, _name(method)), str(int(before.clear_first)), str(int(row.clear_first)),
                     str(int(row.clear_second)), str(int(row.clear_third)), str(int(row.unresolved)),
                     _format_number(row.mean_excess_mse)))
    _table(fig, ("Method", "Orig. first", "New first", "New 2nd", "New 3rd", "Unresolved", "Excess MSE"),
           (.093, .360, .455, .555, .649, .771, .903), rows, top=.706, spacing=.036, size=7.9)
    unresolved = int(new_ranks.scenarios.iloc[0] - new_ranks.clear_first.sum())
    winner = new_ranks.mean_excess_mse.idxmin()
    _paragraph(fig, f"The follow-up had {unresolved} scenarios with no clear winner. "
               f"{WIDE_NAMES.get(winner, _name(winner))} had the smallest mean excess MSE across scenarios "
               f"({_format_number(new_ranks.loc[winner, 'mean_excess_mse'])}). Excess MSE uses the new numerical "
               "leader as the within-scenario reference.", .274)
    _paragraph(fig, "A clear first requires the lowest numerical test MSE and a simultaneous paired interval in "
               "its favour against all nine competitors. Each later clear placing has a unique supported "
               "rank. Every other placement is unresolved.", .180)
    _paragraph(fig, "The repeat report includes the six representative panels for every function, the full rank "
               "distribution and an equal-family-weight comparison.", .101, size=8.5)


def _head_to_head(fig, summary):
    _heading(fig, "Neural fits versus classical fits")
    _paragraph(fig, "The expanded neural predictions are paired directly with the smoothing spline, local linear "
               "regression and the random forest. A negative difference favours the neural fit. Relative "
               "change divides the aggregate difference by the reference’s aggregate mean MSE.", .846)
    records = []
    for modern, label in (("wide_early", "Early"), ("wide_long", "Fixed")):
        for classical in CLASSICAL_COMPARATORS:
            row = _overall(summary, f"{modern}_vs_{classical}")
            records.append((f"{label} − {_name(classical).lower()}", row))
    _label(fig, "Paired differences in noisy test MSE", .754)
    rows = [(label, _signed(row.mean_difference), _effect_interval(row), _format_percent(row.percent_change))
            for label, row in records]
    _table(fig, ("Contrast", "Mean Δ", "95% CI", "Relative Δ"), (.093, .481, .740, .901), rows,
           top=.716, spacing=.038)

    spline_by_n = summary.query("contrast == 'wide_long_vs_smoothing_spline' and stratum == 'n'").copy()
    spline_by_n["level"] = spline_by_n.level.astype(int)
    spline_by_n = spline_by_n.sort_values("level")
    if len(spline_by_n) == 3:
        sizes = [f"{n:,}" for n in spline_by_n.level]
        differences = [_signed(value) for value in spline_by_n.mean_difference]
        _paragraph(fig, f"Expanded fixed minus spline was {differences[0]} at n = {sizes[0]}, {differences[1]} "
                   f"at n = {sizes[1]} and {differences[2]} at n = {sizes[2]}.", .451, width=115, size=8.4)

    _label(fig, "Scenario decisions with multiplicity control", .411)
    rows = [(label, str(int(row.negative_clear)), str(int(row.positive_clear)), str(int(row.unresolved)))
            for label, row in records]
    _table(fig, ("Contrast", "Neural lower", "Classical lower", "Unresolved"), (.093, .540, .723, .901), rows,
           top=.376, spacing=.036)
    spline = _overall(summary, "wide_long_vs_smoothing_spline")
    if spline.scenarios == 150:
        _paragraph(fig, f"Large spline losses at n = 100 contribute to the overall mean advantage for expanded "
                   f"fixed. The 14-contrast intervals favoured the spline in {spline.positive_clear} scenarios "
                   f"and expanded fixed in {spline.negative_clear}.", .101, size=8.4)
    else:
        _paragraph(fig, "Scenario decisions use the 14-contrast family. The first table reports ordinary "
                   "aggregate 95% intervals. The second counts scenario directions supported by simultaneous "
                   "intervals.", .101, size=8.4)


def _stopping(fig, data, original):
    _heading(fig, "Validation-based stopping")
    stopping = _overall(data["budget_summary"], WIDE_STOPPING)
    prior = original["neural_stopping"].loc[lambda rows: rows.stratum.eq("overall")].iloc[0]
    _paragraph(fig, "Both expanded predictions come from one trajectory with the same split, fitted parameters "
               "at each epoch, and optimisation history. Only the selected checkpoint changes.", .846)
    _rect(fig, LEFT, .710, WIDE, .076, TEAL_PALE)
    _text(fig, LEFT+.013, .758, f"{_signed(stopping.mean_difference)} test MSE", size=17, color=TEAL, weight="bold")
    _text(fig, LEFT+.013, .730, f"Expanded early − expanded fixed · 95% CI {_effect_interval(stopping)}",
          size=8.3, color=MUTED)
    _paragraph(fig, f"The original early-minus-fixed estimate was {_signed(prior.mean_difference)} MSE. "
               f"At the larger budget, {stopping.negative_clear} paired scenarios favoured earlier stopping, "
               f"{stopping.positive_clear} favoured the fixed endpoint, and {stopping.unresolved} were unresolved "
               "under the 14-contrast intervals.", .668)
    noisy = data["budget_summary"].query("stratum == 'sigma' and contrast == @WIDE_STOPPING")
    if len(noisy) == 2:
        first, last = noisy.sort_values("level", key=lambda values: values.astype(float)).itertuples(index=False)
        _paragraph(fig, f"Early minus fixed was {_signed(first.mean_difference)} at {_level_name('sigma', first.level)} "
                   f"and {_signed(last.mean_difference)} at {_level_name('sigma', last.level)}.", .605, size=8.6)

    _label(fig, "Selected early epoch and patience", .570)
    selected = data["neural_checkpoints"].loc[lambda rows: rows.stratum.isin(("overall", "n", "sigma"))]
    rows = []
    for row in selected.itertuples(index=False):
        rows.append((_level_name(row.stratum, row.level), f"{row.median_early_epoch:g}",
                     f"{row.q25_early_epoch:g}–{row.q75_early_epoch:g}",
                     f"{row.patience_triggers/row.trajectories:.1%}", f"{row.same_checkpoint/row.trajectories:.1%}"))
    _table(fig, ("Setting", "Median epoch", "Middle 50%", "Patience trigger", "Same epoch as fixed"),
           (.093, .363, .510, .675, .900), rows, top=.531, spacing=.037)
    _paragraph(fig, "Training always ran through the fixed endpoint for this study. The patience trigger limits "
               "which validation checkpoints are eligible to make the early prediction.", .274, size=8.6)

    _label(fig, "Scope and reproduction", .211)
    _paragraph(fig, "The comparison concerns the specified network, optimiser, patience and uniform-design "
               "scenario collection. PROTOCOL.md records the fixed interventions and inference. The root README "
               "documents the rerun, audit and PDF commands. Both reports use the committed repetition-level files.",
               .181, size=8.6)
    _paragraph(fig, "The standalone repeat report provides a function-by-function comparison. The parent study "
               "report and raw losses are in the root report and results directories.", .101, size=8.5)


def build_budget_report(results, original_results, output):
    """Read the locked experiment summaries and write the focused PDF."""
    results, original_results, output = map(Path, (results, original_results, output))
    names = ("budget_summary", "budget_training_paths", "rank_summary", "neural_checkpoints")
    data = {name: pd.read_csv(results / f"{name}.csv") for name in names}
    original = {name: pd.read_csv(original_results / f"{name}.csv") for name in ("rank_summary", "neural_stopping")}
    manifest_path = results / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    pages = (
        ("Follow-up summary", _cover, (data,)),
        ("Study design", _design, (manifest,)),
        ("Factorial comparison", _factorial, (data["budget_summary"],)),
        ("Training diagnostics", _training_paths, (data["budget_training_paths"], data["budget_summary"])),
        ("Stratified effects", _stratified, (data["budget_summary"],)),
        ("Primary ranking", _rankings, (data["rank_summary"], original["rank_summary"])),
        ("Paired comparison", _head_to_head, (data["budget_summary"],)),
        ("Neural comparison", _stopping, (data, original)),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = data["budget_summary"]
    draft = _overall(summary, FIXED_REPLACEMENT).scenarios != 150
    with mpl.rc_context(PDF_STYLE), _pdf_file(output, "A larger neural budget") as pdf:
        for number, (section, draw, args) in enumerate(pages, 1):
            fig = _page(number, section, draft=draft)
            draw(fig, *args)
            pdf.savefig(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=FOLLOWUP / "results")
    parser.add_argument("--original-results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=FOLLOWUP / "report.pdf")
    args = parser.parse_args()
    build_budget_report(args.results, args.original_results, args.output)


if __name__ == "__main__":
    main()
