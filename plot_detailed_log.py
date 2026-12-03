"""Chart the per-step metrics from ddp_train.py's detailed training logging.

Takes a run name, like ddp_train.py, and reads runs/RUN/detailed-log.jsonl
from next to this script.  The file holds one JSON record per line, shaped
like

    {"global_step": 123,
     "norms": {"module.tok_emb.weight": 45.6, ...},
     "losses": [3.91, 3.87, ...],
     "scaler_scale": 65536.0}

Each metric gets its own chart, written to the run directory unless
--output-dir says otherwise:

    model-norms.png   each parameter's L2 norm on a log axis, indexed so that
                      its first logged value is 100
    step-losses.png   the microbatch losses for each step: their mean and
                      their min-max range
    scaler-scale.png  the GradScaler's scale after each step

NaN and infinite values are drawn on a labelled line above everything else.
A metric that the log doesn't hold (losses and the scale are missing from
older logs) is skipped.

--from-step and --to-step (both inclusive, either can be left off) zoom all
of the charts in on a range of steps.  The norms are then indexed to their
values at the first step of the range, and ranked by how much they change
within it.  A Y axis that covers less than a factor of ten is drawn linear
instead of log, so that small movements are readable.

--mark-step draws a dashed red vertical line at a step on every chart, and
can be given more than once.  --plain draws the charts without the xkcd
style, whose deliberately wobbly lines hide the difference between "flat"
and "nearly flat".

Zoomed and plain charts get the step range and -plain added to their names
(model-norms-15300-15370-plain.png and so on), so they sit alongside the
full xkcd set instead of overwriting it.

Usage:
    uv run plot_detailed_log.py my-run
    uv run plot_detailed_log.py my-run --mark-step 15369
    uv run plot_detailed_log.py my-run --mark-step 15369 --plain
    uv run plot_detailed_log.py my-run --from-step 15300 --to-step 15400
    uv run plot_detailed_log.py my-run --output-dir /tmp/charts --top 6
    uv run plot_detailed_log.py my-run --filter 'emb|out_head'
"""

import json
import math
import re
from pathlib import Path

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

# Fixed-order categorical palette; the order is what keeps neighbouring
# colours distinguishable for colour-blind readers, so don't shuffle it.
SERIES_COLOURS = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
BAND_COLOUR = "#9dc8f7"       # a light step of the first series colour
PROBLEM_COLOUR = "#dc3c3d"    # reserved for "something went wrong" marks
MARK_COLOUR = "red"           # --mark-step lines, like ddp_train.py's BEST STEP
BACKGROUND_LINES = "#c2c2c2"
REFERENCE_LINES = "#9c9c9c"

BASE = 100.0

LOG_FILE = "detailed-log.jsonl"
NORMS_CHART = "model-norms"
LOSSES_CHART = "step-losses"
SCALE_CHART = "scaler-scale"

# With this many steps or fewer, each one gets a dot, so that single steps
# can be picked out.
MAX_STEPS_WITH_MARKERS = 80

# At or below this scale, 1/scale overflows float32, so GradScaler's
# unscaling multiplies the gradients by infinity.
SCALE_OVERFLOW_THRESHOLD = 2.0 ** -128


def use_xkcd_style():
    plt.xkcd()
    for font in font_manager.fontManager.ttflist:
        if "xkcd" in font.name.lower():
            plt.rcParams["font.family"] = font.name
            break


def format_tick(value, _position):
    """Plain numbers, not 10^n: the xkcd font has no superscripts."""
    if 1 <= value < 1e9:
        return f"{value:,.0f}"
    return f"{value:g}".upper()


def format_linear_tick(value, _position):
    return f"{value:,.8g}"


def new_chart():
    return plt.subplots(figsize=(8, 6), dpi=100)


def step_marker(steps):
    return "o" if len(steps) <= MAX_STEPS_WITH_MARKERS else None


def plan_y_axis(ax, low, high):
    """Set up the Y axis for positive data running from low to high.

    Data covering a factor of ten or more gets a log axis.  Anything
    narrower gets a linear one, because a log axis has no labelled ticks
    over a narrow range.

    Returns a dict saying whether the axis is log, plus where to put things
    that can't be drawn at their real value: "ceiling" is the height for a
    line of NaN/inf values and "top" the axis limit that leaves room for its
    label; "floor" and "bottom" are the same for zeros on a log axis.
    """
    if low > 0 and high / low >= 10:
        gap = max((high / low) ** 0.15, 2.0)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(format_tick))
        ax.yaxis.set_minor_formatter(NullFormatter())
        return {
            "log": True,
            "ceiling": high * gap, "top": high * gap ** 1.7,
            "floor": low / gap, "bottom": low / gap ** 1.7,
        }
    span = max(high - low, abs(high) * 0.01, 1e-12)
    ax.yaxis.set_major_formatter(FuncFormatter(format_linear_tick))
    return {
        "log": False,
        "ceiling": high + 0.25 * span, "top": high + 0.4 * span,
        "floor": None, "bottom": None,
    }


def label_reference_line(ax, y, text):
    ax.axhline(y, color=REFERENCE_LINES, linewidth=1, zorder=0)
    ax.annotate(
        text, xy=(0, y), xycoords=("axes fraction", "data"),
        xytext=(6, 4), textcoords="offset points", fontsize=10,
    )


def mark_steps(ax, marks):
    for step in marks:
        ax.axvline(step, color=MARK_COLOUR, linestyle="--", linewidth=1.5,
                   label=f"STEP {step:,}", zorder=4)


def finish_chart(fig, ax, title, subtitle, output, marks, legend_title=None):
    mark_steps(ax, marks)
    ax.set_xlabel("GLOBAL STEP")
    # Whole steps, written out in full: no "+1.53e4" offset in the corner.
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.ticklabel_format(axis="x", useOffset=False, style="plain")
    ax.set_title(title, pad=26)
    ax.annotate(subtitle, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 8),
                textcoords="offset points", fontsize=10, ha="center",
                va="bottom")

    # Lay out before adding the legend so the axes keep their full size;
    # bbox_inches="tight" then widens the saved image to fit the legend in.
    fig.tight_layout()
    if ax.get_legend_handles_labels()[0]:
        ax.legend(
            loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
            fontsize=10, title=legend_title, title_fontsize=10,
            alignment="left",
        )

    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    click.echo(f"Wrote {output}", err=True)


def read_records(path):
    """Read one JSON record per line."""
    with open(path) as f:
        lines = f.read().splitlines()
    records = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            if error.msg == "Extra data":
                raise click.ClickException(
                    f"{path}, line {line_number}: more than one record on the "
                    "line; run fix_norms_jsonl.py on the file first."
                )
            if line_number == len(lines):
                # A run that is still going, or was killed mid-write.
                click.echo(
                    f"Warning: ignoring incomplete final line {line_number}.",
                    err=True,
                )
                continue
            raise click.ClickException(
                f"{path}, line {line_number}: not valid JSON ({error.msg})"
            )
    return records


def split_runs(records):
    """Split where global_step stops increasing: the log file is opened in
    append mode, so several training runs can end up in the same file."""
    runs = []
    for record in records:
        if runs and record["global_step"] > runs[-1][-1]["global_step"]:
            runs[-1].append(record)
        else:
            runs.append([record])
    return runs


def drop_dead_tail(run):
    """Cut the run off just after the first step where every norm is NaN/inf.

    Nothing after that tells us anything, and it squashes the interesting
    part of every chart up against the left-hand edge.
    """
    for index, record in enumerate(run):
        if not any(math.isfinite(norm) for norm in record["norms"].values()):
            end = index + 1
            if end < len(run):
                click.echo(
                    f"Every parameter is NaN/inf from step {record['global_step']}; "
                    f"dropping the {len(run) - end} records after it "
                    "(--keep-tail to keep them).",
                    err=True,
                )
            return run[:end]
    return run


def restrict_to_steps(run, from_step, to_step):
    """The records with from_step <= global_step <= to_step, and the record
    just before them (or None), which the scale summary needs in order to
    tell whether the first step in the range was skipped."""
    wanted = [
        index for index, record in enumerate(run)
        if (from_step is None or record["global_step"] >= from_step)
        and (to_step is None or record["global_step"] <= to_step)
    ]
    if not wanted:
        return [], None
    previous = run[wanted[0] - 1] if wanted[0] > 0 else None
    return [run[index] for index in wanted], previous


def plot_norms(run, output, marks, top, name_filter, raw, zoomed):
    names = list(run[0]["norms"])
    if name_filter:
        pattern = re.compile(name_filter)
        names = [name for name in names if pattern.search(name)]
        if not names:
            raise click.ClickException(f"No parameter names match {name_filter!r}")

    steps = np.array([record["global_step"] for record in run])
    norms = np.array(
        [[record["norms"].get(name, np.nan) for record in run] for name in names],
        dtype=float,
    )

    if raw:
        values = norms
    else:
        initial = norms[:, 0]
        usable = np.isfinite(initial) & (initial > 0)
        if not usable.all():
            skipped = [name for name, ok in zip(names, usable) if not ok]
            click.echo(
                f"Skipping {len(skipped)} parameters whose first logged norm is "
                "zero or not finite, so can't be indexed to 100 (--raw shows "
                "them): " + ", ".join(skipped),
                err=True,
            )
            names = [name for name, ok in zip(names, usable) if ok]
            norms = norms[usable]
            initial = initial[usable]
        if not names:
            click.echo("No parameters left to plot; skipping the norms chart.",
                       err=True)
            return
        values = norms / initial[:, None] * BASE

    finite = np.isfinite(values)
    positive = finite & (values > 0)
    if not positive.any():
        click.echo("No finite, positive norms in these steps; skipping the "
                   "norms chart.", err=True)
        return

    fig, ax = new_chart()
    axis = plan_y_axis(ax, values[positive].min(), values[positive].max())

    # Non-finite values sit on a line above the largest real one.
    plotted = np.where(finite, values, axis["ceiling"])
    if axis["log"]:
        plotted = np.where(plotted > 0, plotted, np.nan)  # can't show 0

    # Rank by the largest relative move away from the starting value, in
    # either direction, looking only at real numbers.
    # (Relative to the first positive value, which is the first value unless
    # --raw has let in parameters that start at zero.)
    first_positive = np.argmax(positive, axis=1)
    reference = values[np.arange(len(values)), first_positive]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_change = np.abs(np.log(values / reference[:, None]))
    log_change = np.where(positive, log_change, 0.0)
    score = log_change.max(axis=1)
    order = np.argsort(-score, kind="stable")
    highlighted = list(order[:top])
    background = list(order[top:])

    marker = step_marker(steps)

    # The background lines skip xkcd's white outline, which would otherwise
    # rub out their neighbours where they bunch together.
    for i in background:
        ax.plot(steps, plotted[i], color=BACKGROUND_LINES, linewidth=0.8,
                zorder=1, path_effects=[])
    for colour, i in zip(SERIES_COLOURS, highlighted):
        ax.plot(steps, plotted[i], color=colour, linewidth=2, marker=marker,
                markersize=4, label=names[i].upper(), zorder=2)

    if not finite.all():
        ax.set_ylim(top=axis["top"])  # headroom for the label
        label_reference_line(ax, axis["ceiling"], "NAN / INF")
    if not raw:
        ax.axhline(BASE, color=REFERENCE_LINES, linewidth=1, zorder=0)

    if raw:
        ax.set_ylabel("L2 NORM")
    elif zoomed:
        ax.set_ylabel(f"L2 NORM (VALUE AT STEP {steps[0]:,} = {BASE:g})")
    else:
        ax.set_ylabel(f"L2 NORM (FIRST LOGGED VALUE = {BASE:g})")
    title = "PARAMETER NORMS" if raw else "PARAMETER NORMS, INDEXED TO 100"
    subtitle = f"{len(highlighted)} MOST-CHANGED PARAMETERS IN COLOUR"
    if background:
        subtitle += f"; THE OTHER {len(background)} IN GREY"
    finish_chart(fig, ax, title, subtitle, output, marks,
                 legend_title="LARGEST RELATIVE CHANGE FIRST")

    # The same information as a table, most-changed first.
    width = max(len(names[i]) for i in order)
    unit = "norm" if raw else "index"
    click.echo(f"{'parameter':<{width}}  {'first norm':>12}  "
               f"{'min ' + unit:>12}  {'max ' + unit:>12}  first NaN/inf at step")
    for i in order:
        real = values[i][finite[i]]
        bad = np.flatnonzero(~finite[i])
        first_bad = str(steps[bad[0]]) if len(bad) else "-"
        low = f"{real.min():12.4g}" if len(real) else f"{'-':>12}"
        high = f"{real.max():12.4g}" if len(real) else f"{'-':>12}"
        click.echo(
            f"{names[i]:<{width}}  {norms[i, 0]:12.4g}  {low}  {high}  {first_bad}"
        )


def plot_losses(run, output, marks):
    """One step's losses are its microbatch losses: show their mean and range."""
    if not any(record.get("losses") for record in run):
        click.echo("No losses in this log; skipping the loss chart.", err=True)
        return

    steps = np.array([record["global_step"] for record in run])
    mean = np.full(len(run), np.nan)
    low = np.full(len(run), np.nan)
    high = np.full(len(run), np.nan)
    logged = np.zeros(len(run), dtype=int)
    bad = np.zeros(len(run), dtype=int)
    for i, record in enumerate(run):
        losses = np.asarray(record.get("losses") or [], dtype=float)
        good = losses[np.isfinite(losses) & (losses > 0)]  # log axis: no zeros
        logged[i] = len(losses)
        bad[i] = int((~np.isfinite(losses)).sum())
        if len(good):
            mean[i], low[i], high[i] = good.mean(), good.min(), good.max()

    if np.isnan(mean).all():
        click.echo("No finite losses in these steps; skipping the loss chart.",
                   err=True)
        return

    fig, ax = new_chart()
    marker = step_marker(steps)
    axis = plan_y_axis(ax, np.nanmin(low), np.nanmax(high))
    if axis["log"]:
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    # Like the grey lines on the norms chart, the band skips xkcd's white
    # outline, which would otherwise swallow it where it is narrow.
    ax.fill_between(steps, low, high, color=BAND_COLOUR, alpha=0.6, linewidth=0,
                    label="MIN–MAX ACROSS MICROBATCHES", zorder=1,
                    path_effects=[])
    ax.plot(steps, mean, color=SERIES_COLOURS[0], linewidth=2, marker=marker,
            markersize=4, label="MEAN OF FINITE LOSSES", zorder=2)

    affected = bad > 0
    if affected.any():
        ax.set_ylim(top=axis["top"])  # headroom for the label
        label_reference_line(ax, axis["ceiling"], "NAN / INF")
        ax.plot(steps[affected], np.full(affected.sum(), axis["ceiling"]),
                linestyle="none", marker="|", markersize=10,
                color=PROBLEM_COLOUR, label="STEP HAD A NAN / INF LOSS",
                zorder=3, path_effects=[])

    ax.set_ylabel("LOSS")
    per_step = int(np.median(logged[logged > 0]))
    finish_chart(fig, ax, "TRAINING LOSS PER STEP",
                 f"{per_step} MICROBATCH LOSSES PER STEP", output, marks)

    total = int(logged.sum())
    total_bad = int(bad.sum())
    click.echo(f"\nLosses: {total:,} microbatch losses over {len(steps):,} steps.")
    if total_bad:
        click.echo(
            f"  {total_bad:,} ({total_bad / total:.1%}) were NaN/inf, spread over "
            f"{int(affected.sum()):,} steps; the first was at step "
            f"{steps[np.argmax(affected)]}."
        )
        after = slice(int(np.argmax(affected)), None)
        click.echo(
            f"  From that step on, {bad[after].sum() / logged[after].sum():.1%} of "
            f"microbatch losses were NaN/inf and {affected[after].mean():.1%} of "
            "steps had at least one."
        )
    else:
        click.echo("  None were NaN/inf.")


def plot_scale(run, output, marks, previous):
    """The GradScaler's scale.  It is logged after scaler.update(), so the
    value against step N is the one step N+1 will use, and a fall at step N
    means that step N's optimiser step was skipped."""
    scales = np.array(
        [record.get("scaler_scale", np.nan) for record in run], dtype=float
    )
    if np.isnan(scales).all():
        click.echo("No scaler scale in this log; skipping the scale chart.", err=True)
        return

    steps = np.array([record["global_step"] for record in run])
    positive = scales > 0
    zero = scales == 0

    fig, ax = new_chart()
    marker = step_marker(steps)
    lowest = scales[positive].min() if positive.any() else 0.0
    highest = scales[positive].max() if positive.any() else 0.0
    axis = plan_y_axis(ax, lowest, highest)

    # A log axis can't show zero, so zeros are drawn on a labelled line of
    # their own below the smallest real value.
    zero_on_log_axis = axis["log"] and zero.any()
    plotted = np.where(zero, axis["floor"], scales) if zero_on_log_axis else scales

    # Draw the data before touching the axis limits: setting one limit first
    # would switch off autoscaling and leave the other at its empty-chart
    # default, cutting the data off.
    ax.plot(steps, plotted, color=SERIES_COLOURS[0], linewidth=2, marker=marker,
            markersize=4, zorder=2)
    if zero_on_log_axis:
        ax.set_ylim(bottom=axis["bottom"])
        label_reference_line(ax, axis["floor"], "ZERO")
    # Only worth drawing (and stretching the axis for) if the scale has got
    # somewhere near it.
    if axis["log"] and lowest < SCALE_OVERFLOW_THRESHOLD * 1e10:
        label_reference_line(ax, SCALE_OVERFLOW_THRESHOLD,
                             "AT OR BELOW HERE, 1 / SCALE IS INFINITE")

    ax.set_ylabel("SCALE")
    finish_chart(fig, ax, "GRADSCALER SCALE",
                 "AS LOGGED AFTER EACH STEP'S UPDATE", output, marks)

    # The record before the charted steps, if there is one, says whether the
    # first charted step was itself a fall.
    before = np.nan if previous is None else previous.get("scaler_scale", np.nan)
    fell = np.flatnonzero(np.diff(scales, prepend=before) < 0)
    click.echo(f"\nScaler scale: lowest value {np.nanmin(scales):.4g}, "
               f"final value {scales[-1]:.4g}.")
    if len(fell):
        click.echo(
            f"  It fell on {len(fell):,} steps (each one a skipped optimiser "
            f"step), first at step {steps[fell[0]]} and last at step "
            f"{steps[fell[-1]]}."
        )
    elif zero.all():
        click.echo("  It was zero throughout, so skipped steps can't be seen here.")
    else:
        click.echo("  It never fell, so no optimiser steps were skipped.")
    if zero.any() and not zero.all():
        click.echo(
            f"  It reached zero at step {steps[np.argmax(zero)]}; skipped steps "
            "after that no longer show up as falls."
        )
    overflowing = np.flatnonzero(scales <= SCALE_OVERFLOW_THRESHOLD)
    if len(overflowing):
        click.echo(
            f"  It was at or below 2**-128, where 1/scale overflows float32, "
            f"from step {steps[overflowing[0]]}."
        )


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("run")
@click.option(
    "-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory to write the charts to.  [default: the run directory]",
)
@click.option(
    "--top", type=click.IntRange(0, len(SERIES_COLOURS)), default=8,
    show_default=True,
    help="Norms chart: how many of the most-changed parameters to colour.",
)
@click.option(
    "--filter", "name_filter", default=None, metavar="REGEX",
    help="Norms chart: only include parameters whose name matches this regex.",
)
@click.option(
    "--run", "run_index", type=int, default=-1, show_default=True,
    help="Which run in the file to plot, if it holds several (-1 is the last).",
)
@click.option(
    "--raw", is_flag=True,
    help="Norms chart: plot the norms as logged instead of indexing them to 100.",
)
@click.option(
    "--keep-tail", is_flag=True,
    help="Keep the steps after every parameter has gone NaN/inf.",
)
@click.option(
    "--from-step", type=int, default=None, metavar="STEP",
    help="Only chart steps from this one onwards.",
)
@click.option(
    "--to-step", type=int, default=None, metavar="STEP",
    help="Only chart steps up to and including this one.",
)
@click.option(
    "--mark-step", "marks", type=int, multiple=True, metavar="STEP",
    help="Draw a dashed red vertical line at this step on every chart.  "
         "Can be given more than once.",
)
@click.option(
    "--plain", is_flag=True,
    help="Draw without the xkcd style, and add -plain to the chart file names.",
)
def main(run, output_dir, top, name_filter, run_index, raw, keep_tail,
         from_step, to_step, marks, plain):
    """Chart the detailed training log for RUN: norms, losses and scaler scale."""
    run_dir = Path(__file__).resolve().parent / "runs" / run
    if not run_dir.is_dir():
        raise click.ClickException(f"Could not find run dir {run_dir}")
    path = run_dir / LOG_FILE
    if not path.is_file():
        raise click.ClickException(f"Could not find {path}")
    if output_dir is None:
        output_dir = run_dir
    elif not output_dir.is_dir():
        raise click.ClickException(f"Could not find output dir {output_dir}")

    records = read_records(path)
    if not records:
        raise click.ClickException(f"No records found in {path}")
    runs = split_runs(records)
    if len(runs) > 1:
        click.echo(
            f"Found {len(runs)} runs in the file; plotting run {run_index} "
            "(use --run to choose another).",
            err=True,
        )
    try:
        run = runs[run_index]
    except IndexError:
        raise click.ClickException(
            f"--run {run_index} is out of range: the file holds {len(runs)} runs"
        )
    if not keep_tail:
        run = drop_dead_tail(run)

    zoomed = from_step is not None or to_step is not None
    previous = None
    if zoomed:
        run, previous = restrict_to_steps(run, from_step, to_step)
        if not run:
            raise click.ClickException(
                "No steps in that range"
                + ("" if keep_tail else " (--keep-tail keeps the steps after "
                   "every parameter has gone NaN/inf)")
            )

    first_step, last_step = run[0]["global_step"], run[-1]["global_step"]
    out_of_range = [step for step in marks if not first_step <= step <= last_step]
    if out_of_range:
        click.echo(
            f"Not marking {', '.join(str(step) for step in out_of_range)}: "
            f"outside the charted steps ({first_step} to {last_step}).",
            err=True,
        )
    marks = [step for step in marks if first_step <= step <= last_step]

    if not plain:
        use_xkcd_style()
    suffix = f"-{first_step}-{last_step}" if zoomed else ""
    suffix += "-plain.png" if plain else ".png"
    plot_norms(run, output_dir / (NORMS_CHART + suffix), marks, top,
               name_filter, raw, zoomed)
    plot_losses(run, output_dir / (LOSSES_CHART + suffix), marks)
    plot_scale(run, output_dir / (SCALE_CHART + suffix), marks, previous)


if __name__ == "__main__":
    main()
