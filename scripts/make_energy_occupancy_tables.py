"""Generate the Energy and Occupancy method-coverage LaTeX tables.


Run from the DXBench project root:

    python3 scripts/make_energy_occupancy_tables.py

Writes tab_energy_method_coverage.tex and tab_occupancy_method_coverage.tex
into paper-dxbenchmarking/. Both are covariate scenarios with only two or three
monitored columns, so (unlike the French Motor covariate table) tools become
column groups and each method is one row.

"""

from __future__ import annotations

import glob
import json
import os
from typing import Any

from make_french_motor_tables import _usable, escape, flatten, fmt_flag, method_families

RESULTS = "results"
OUT_DIR = "paper-dxbenchmarking"

TOOL_ORDER = ["Evidently", "NannyML", "Alibi-Detect", "Frouros"]
FAMILIES = [("batch_dd", "Batch DD", "B"), ("online_dd", "Online DD", "S")]

# dataset -> (results prefix, [(result column, header label)], caption name, font size)
DATASETS = {
    "energy": (
        "results_energy_covariate_",
        [("consumption", "Consumption"), ("temp_outside", "Temp. Outside")],
        "Energy",
        r"\small",
    ),
    "occupancy": (
        "results_occupancy_covariate_",
        [("measured", "Occupancy"), ("co2", "CO2"), ("temperature", "Temperature")],
        "Occupancy",
        r"\footnotesize",
    ),
}


def load(prefix: str) -> dict[tuple[str, str], dict]:
    """Newest *usable* results file per tool -> {(tool, method): record}."""
    best: dict[str, tuple[str, str]] = {}
    for fp in glob.glob(os.path.join(RESULTS, prefix + "*.json")):
        stem = os.path.basename(fp)[len(prefix) : -len(".json")]
        tool, _, ts = stem.rpartition("_")
        if (tool not in best or ts > best[tool][1]) and _usable(fp):
            best[tool] = (fp, ts)

    records: dict[tuple[str, str], dict] = {}
    for fp, _ in best.values():
        for rec in flatten(json.load(open(fp, encoding="utf-8"))):
            records[(rec["test_information"]["framework"], rec["method"])] = rec
    return records


def fmt_value(v: Any) -> str:
    """Three significant digits, scientific notation outside [1e-3, 1e4)."""
    if v is None or isinstance(v, bool):
        return "--"
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "--"
    if x != x:  # NaN
        return "--"
    if x in (float("inf"), float("-inf")):
        return r"$\infty$" if x > 0 else r"$-\infty$"
    if x == 0:
        return "0.0"
    if abs(x) < 1e-3 or abs(x) >= 1e4:
        mant, exp = f"{x:.2e}".split("e")
        return rf"${mant}{{\times}}10^{{{int(exp)}}}$"
    if abs(x) < 1:
        return f"{x:.3f}"
    if abs(x) < 100:
        return f"{x:.2f}"
    return f"{x:.0f}"


def coverage_table(dataset: str) -> str:
    prefix, variables, name, size = DATASETS[dataset]
    records = load(prefix)
    families = method_families()

    by_method: dict[str, dict[str, dict]] = {}
    fam_of: dict[str, str] = {}
    for (tool, method), rec in records.items():
        family = families.get((tool, method))
        if tool not in TOOL_ORDER or family not in {f for f, _, _ in FAMILIES}:
            continue
        by_method.setdefault(method, {})[tool] = rec
        fam_of[method] = family

    nvar = len(variables)
    ncols = 1 + 2 * nvar * len(TOOL_ORDER) + 1
    tool_header = " & ".join(
        rf"\multicolumn{{{2 * nvar}}}{{c}}{{\textbf{{{t}}}}}" for t in TOOL_ORDER
    )
    tool_rules = "".join(
        rf"\cmidrule(lr){{{2 + 2 * nvar * i}-{1 + 2 * nvar * (i + 1)}}}"
        for i in range(len(TOOL_ORDER))
    )
    var_header = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{{label}}}" for _ in TOOL_ORDER for _, label in variables
    )
    var_rules = "".join(
        rf"\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(nvar * len(TOOL_ORDER))
    )

    lines = [
        "% Auto-generated -- do not hand-edit. Regenerate via:",
        "%   python3 scripts/make_energy_occupancy_tables.py",
        r"\begin{sidewaystable}[p]",
        r"\centering",
        rf"\caption{{{name} dataset: per-method D-value and drift verdict for every tool"
        r" implementing it.}",
        rf"\label{{tab:{dataset}-method-coverage}}",
        size,
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l" + "cc" * nvar * len(TOOL_ORDER) + r"c@{}}",
        r"\toprule",
        r"\textbf{Method} & " + tool_header + r" & \textbf{Mode} \\",
        tool_rules,
        r" & " + var_header + r" &  \\",
        var_rules,
        r" & " + " & ".join(["D-value & Drift?"] * nvar * len(TOOL_ORDER)) + r" &  \\",
        r"\midrule",
    ]
    for family, label, mode in FAMILIES:
        methods = sorted(m for m, f in fam_of.items() if f == family)
        rows = []
        for method in methods:
            cells = []
            for tool in TOOL_ORDER:
                rec = by_method[method].get(tool)
                stat = (rec or {}).get("statistic") or {}
                func = (rec or {}).get("functional") or {}
                for var, _ in variables:
                    cells += [fmt_value(stat.get(var)), fmt_flag(func.get(var))]
            if all(c == "--" for c in cells):
                continue  # every implementing tool produced nothing on these columns
            rows.append(f"{escape(method)} & " + " & ".join(cells) + rf" & {mode} \\")
        if rows:
            lines.append(rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\textit{{{label}}}}} \\")
            lines += rows
            lines.append(r"\addlinespace")
    if lines[-1] == r"\addlinespace":
        lines.pop()
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        "}",
        r"\vspace{2pt}",
        "",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        r"\textbf{Mode}: B = Batch, S = Streaming/online (\S~\ref{sec:summary-Drift-Detection}).",
        r"Rows follow \texttt{dxbench.methods} (\emph{Batch DD}/\emph{Online DD}); concept-drift",
        r"methods are omitted, so River, which registers only those, has no column.",
        r"\cmark/\xmark\ = drift/no-drift; -- = unavailable, not applicable, or no decision.",
        r"D-values are tool-specific and not comparable.",
        r"\end{minipage}",
        "",
        r"\end{sidewaystable}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    for dataset in DATASETS:
        path = os.path.join(OUT_DIR, f"tab_{dataset}_method_coverage.tex")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(coverage_table(dataset))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
