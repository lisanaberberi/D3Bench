"""Regenerate the non-functional figures (energy, french-motor, elec2) for the paper.

Mirrors the aggregation/plot cells in visualization_method_coverage.ipynb
("Non-Functional Metrics per Tool" / "Plot Non-Functional Metrics per Tool"):
for each of the energy/occupancy datasets, reads the most recent non-empty
per-tool result JSON under scripts/, and for each tool averages runtime,
CPU time, and memory across every method it implements (each method's own
"avg" is itself already averaged over its repeated executions per
test_information.repetitions). Run from the DXBench project root or from
results/: `python scripts/generate_nonfunctional_figure.py`.
"""

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

if not Path("datafiles").exists() and Path("../datafiles").exists():
    os.chdir("..")

import dxbench

RESULTS_DIR = Path("results")

# Figure name -> (output PDF, {panel label: results-file prefix}). Pick one on the
# command line, e.g. `python scripts/generate_nonfunctional_figure.py energy`;
# the default is french-motor.
# The scenario segment belongs in the prefix because it is not always
# "covariate": the Elec2 scenarios are concept runs. Spelling the prefix out also
# keeps "elec2" from swallowing "elec2_injected", since one name prefixes the other.
FIGURES = {
    "energy": (
        Path("paper-dxbenchmarking/fig-nonfunctional-energy-occupancy.pdf"),
        {"Energy": "results_energy_covariate_", "Occupancy": "results_occupancy_covariate_"},
    ),
    "french-motor": (
        Path("paper-dxbenchmarking/fig-nonfunctional-french-motor.pdf"),
        {
            "French Motor Covariate": "results_french_motor_covariate_",
            "French Motor Prior": "results_french_motor_prior_",
        },
    ),
    "elec2": (
        Path("paper-dxbenchmarking/fig-nonfunctional-elec2-elec2injected.pdf"),
        {"Elec2": "results_elec2_concept_", "Elec2 (injected)": "results_elec2_injected_concept_"},
    ),
}
figure_name = sys.argv[1] if len(sys.argv) > 1 else "french-motor"
if figure_name not in FIGURES:
    raise SystemExit(f"Unknown figure {figure_name!r}; choose one of {sorted(FIGURES)}")
OUTPUT_PATH, DATASETS = FIGURES[figure_name]

excluded_tool = "Menelaus"
tool_names = [name for name in dxbench.TOOLS if name != excluded_tool]

# Method families plotted per figure (None = every family the run produced).

FAMILIES_BY_FIGURE = {"energy": {"batch_dd", "online_dd"}}
plotted_families = FAMILIES_BY_FIGURE.get(figure_name)
FAMILY_OF_CLASS = {
    str(cls): family
    for name in tool_names
    for family in ("batch_dd", "online_dd", "batch_cd", "online_cd")
    for cls in (getattr(dxbench.TOOLS[name], f"{family}_methods") or {}).values()
}


def in_plotted_families(entry):
    # Results written before the package was renamed d3bench -> dxbench store
    # "<class 'd3bench.tools....'>"; map them onto the current class names.
    method_class = entry["method_class"].replace("'d3bench.", "'dxbench.")
    return plotted_families is None or FAMILY_OF_CLASS.get(method_class) in plotted_families
slug_to_tool = {name.lower().replace("-", ""): name for name in tool_names}


def latest_result_files(prefix):
    """Most recent result JSON per tool for a given scenario prefix."""
    by_tool = defaultdict(list)
    for f in RESULTS_DIR.glob(f"{prefix}*.json"):
        match = re.fullmatch(rf"{re.escape(prefix)}(\w+?)_(\d{{14}})\.json", f.name)
        if match is None:
            continue
        slug, timestamp = match.groups()
        if slug in slug_to_tool:
            by_tool[slug_to_tool[slug]].append((timestamp, f))
    return {tool: max(runs)[1] for tool, runs in by_tool.items()}


NONFUNCTIONAL_METRICS = {
    "Runtime (avg) [ms]": lambda entry: entry["runtime"]["avg"] * 1000,
    "CPU time (avg) [ms]": lambda entry: entry["cputime"]["avg"] * 1000,
    "Memory (avg) [MiB]": lambda entry: entry["memory"]["avg"],
}


def nonfunctional_stats(label, prefix):
    """Mean/std of each metric per tool, aggregated across all methods it implements."""
    rows = []
    for tool, path in latest_result_files(prefix).items():
        entries = [
            entry
            for group in json.loads(path.read_text())
            for entry in group
            if in_plotted_families(entry)
        ]
        if not entries:
            # The file exists but the tool produced no reports -- e.g. Alibi-Detect,
            # Evidently and NannyML on a supervised concept run, where their methods
            # are either unregistered or excluded from the error stream. Skipping
            # keeps them off the axis instead of drawing NaN bars.
            continue
        for metric, extract in NONFUNCTIONAL_METRICS.items():
            values = pd.Series([extract(entry) for entry in entries])
            rows.append(
                {"Tool": tool, "Metric": metric, "Mean": values.mean(), "Std": values.std(ddof=0)}
            )
    if not rows:
        raise SystemExit(
            f"No usable result files for {label!r} (prefix {prefix!r}) under {RESULTS_DIR}/. "
            "Check the scenario segment of the prefix -- covariate scenarios are named "
            "'results_<dataset>_covariate_<tool>_<timestamp>.json', concept ones "
            "'results_<dataset>_concept_...'."
        )
    return pd.DataFrame(rows)


nonfunctional_tables = {
    label: nonfunctional_stats(label, prefix) for label, prefix in DATASETS.items()
}

METRIC_COLORS = {
    "Runtime (avg) [ms]": "#2a78d6",  # blue
    "CPU time (avg) [ms]": "#008300",  # green
    "Memory (avg) [MiB]": "#e87ba4",  # magenta
}
metrics = list(NONFUNCTIONAL_METRICS)
n_metrics = len(metrics)
bar_width = 0.8 / n_metrics

fig, axes = plt.subplots(
    1, len(DATASETS), figsize=(6.5 * len(DATASETS), 4.5), sharey=True, squeeze=False
)
axes = axes[0]  # squeeze=False keeps a single-dataset run indexable

for panel, (ax, label) in enumerate(zip(axes, DATASETS)):
    table = nonfunctional_tables[label]
    tools = [t for t in tool_names if t in table["Tool"].unique()]
    x = range(len(tools))

    for i, metric in enumerate(metrics):
        sub = table[table["Metric"] == metric].set_index("Tool").reindex(tools)
        offsets = [xi + (i - (n_metrics - 1) / 2) * bar_width for xi in x]
        ax.bar(
            offsets,
            sub["Mean"],
            width=bar_width,
            yerr=sub["Std"],
            capsize=3,
            color=METRIC_COLORS[metric],
            label=metric,
            error_kw={"ecolor": "black", "elinewidth": 1},
        )

    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(tools, rotation=20, ha="right")
    ax.set_title(f"({chr(ord('a') + panel)}) {label}")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

axes[0].set_ylabel("Values (log scale)")
# One shared legend above the panels, outside every plot area: placed inside
# panel (a) it covered the tallest bars (e.g. French Motor covariate).
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0),
    ncol=n_metrics, fontsize=9, frameon=False,
)
plt.tight_layout()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_PATH, bbox_inches="tight")
print(f"Wrote {OUTPUT_PATH}")
