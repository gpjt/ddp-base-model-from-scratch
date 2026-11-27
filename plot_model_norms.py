"""Chart per-parameter L2 norms logged during training.

Takes a run name, like ddp_train.py, and reads runs/RUN/model-norms.jsonl
from next to this script.  The chart is written to the same run directory
unless -o says otherwise.  The file holds records shaped like

    {"global_step": 123, "norms": {"tok_emb.weight": 45.6, ...}}

and plots step on the X axis against each parameter's norm on a log Y axis,
with every norm indexed so that its first logged value is 100.  NaN and
infinite norms are drawn on a line above everything else.

The file must be proper JSONL, one record per line.  A log written without
newlines between the records needs a pass through fix_norms_jsonl.py first.

Usage:
    uv run plot_norms.py my-run
    uv run plot_norms.py my-run -o norms.png --top 6
    uv run plot_norms.py my-run --filter 'emb|out_head'
"""

import json
import re
from pathlib import Path

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter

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
BACKGROUND_LINES = "#c2c2c2"
REFERENCE_LINES = "#9c9c9c"

BASE = 100.0

NORMS_FILE = "model-norms.jsonl"
CHART_FILE = "model-norms.png"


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


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("run")
@click.option(
    "-o", "--output", type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help=f"Where to write the chart.  [default: {CHART_FILE} in the run directory]",
)
@click.option(
    "--top", type=click.IntRange(0, len(SERIES_COLOURS)), default=8,
    show_default=True,
    help="How many of the most-changed parameters to colour.",
)
@click.option(
    "--filter", "name_filter", default=None, metavar="REGEX",
    help="Only include parameters whose name matches this regex.",
)
@click.option(
    "--run", "run_index", type=int, default=-1, show_default=True,
    help="Which run in the file to plot, if it holds several (-1 is the last).",
)
@click.option(
    "--raw", is_flag=True,
    help="Plot the norms as logged instead of indexing them to 100.",
)
@click.option(
    "--keep-tail", is_flag=True,
    help="Keep the steps after every parameter has gone NaN/inf.",
)
def main(run, output, top, name_filter, run_index, raw, keep_tail):
    """Chart the per-parameter L2 norms logged for RUN against global step."""
    run_dir = Path(__file__).resolve().parent / "runs" / run
    if not run_dir.is_dir():
        raise click.ClickException(f"Could not find run dir {run_dir}")
    path = run_dir / NORMS_FILE
    if not path.is_file():
        raise click.ClickException(f"Could not find {path}")
    if output is None:
        output = run_dir / CHART_FILE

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

    # Nothing after "everything is NaN" tells us anything, and it squashes
    # the interesting part of the chart up against the left-hand edge.
    all_bad = ~np.isfinite(norms).any(axis=0)
    if all_bad.any() and not keep_tail:
        end = int(np.argmax(all_bad)) + 1
        if end < len(steps):
            click.echo(
                f"Every parameter is NaN/inf from step {steps[end - 1]}; "
                f"dropping the {len(steps) - end} records after it "
                "(--keep-tail to keep them).",
                err=True,
            )
            steps, norms = steps[:end], norms[:, :end]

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
            raise click.ClickException("No parameters left to plot")
        values = norms / initial[:, None] * BASE

    finite = np.isfinite(values)
    positive = finite & (values > 0)
    if not positive.any():
        raise click.ClickException("No finite, positive norms to plot")

    # Non-finite values sit on a line one decade above the largest real one.
    ceiling = 10 ** (np.ceil(np.log10(values[positive].max())) + 1)
    plotted = np.where(finite, values, ceiling)
    plotted = np.where(plotted > 0, plotted, np.nan)  # log axis can't show 0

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

    use_xkcd_style()
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    marker = "o" if len(steps) < 2 else None

    # The background lines skip xkcd's white outline, which would otherwise
    # rub out their neighbours where they bunch together.
    for i in background:
        ax.plot(steps, plotted[i], color=BACKGROUND_LINES, linewidth=0.8,
                marker=marker, zorder=1, path_effects=[])
    for colour, i in zip(SERIES_COLOURS, highlighted):
        ax.plot(steps, plotted[i], color=colour, linewidth=2, marker=marker,
                label=names[i].upper(), zorder=2)

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(format_tick))
    ax.yaxis.set_minor_formatter(NullFormatter())
    if not finite.all():
        ax.axhline(ceiling, color=REFERENCE_LINES, linewidth=1, zorder=0)
        ax.set_ylim(top=ceiling * 4)  # headroom for the label
        ax.annotate(
            "NAN / INF", xy=(0, ceiling), xycoords=("axes fraction", "data"),
            xytext=(6, 4), textcoords="offset points", fontsize=10,
        )
    if not raw:
        ax.axhline(BASE, color=REFERENCE_LINES, linewidth=1, zorder=0)

    ax.set_xlabel("GLOBAL STEP")
    ax.set_ylabel("L2 NORM" if raw else f"L2 NORM (FIRST LOGGED VALUE = {BASE:g})")
    title = "PARAMETER NORMS" if raw else "PARAMETER NORMS, INDEXED TO 100"
    subtitle = f"{len(highlighted)} MOST-CHANGED PARAMETERS IN COLOUR"
    if background:
        subtitle += f"; THE OTHER {len(background)} IN GREY"
    ax.set_title(title, pad=26)
    ax.annotate(subtitle, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 8),
                textcoords="offset points", fontsize=10, ha="center",
                va="bottom")

    # Lay out before adding the legend so the axes keep their full size;
    # bbox_inches="tight" then widens the saved image to fit the legend in.
    fig.tight_layout()
    if highlighted:
        ax.legend(
            loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
            fontsize=10, title="LARGEST RELATIVE CHANGE FIRST",
            title_fontsize=10, alignment="left",
        )

    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    click.echo(f"Wrote {output}", err=True)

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


if __name__ == "__main__":
    main()
