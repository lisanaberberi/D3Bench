"""Generate the Elec2 concept-drift LaTeX table.

A concept scenario produces a different shape of result from the covariate ones:
dxbench.supervised streams a single 0/1 misclassification sequence, so a detector
returns one verdict replicated across every column and no per-column statistic at
all. 

Run from the D3Bench project root:

    python3 scripts/make_elec2_tables.py
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Iterator

RESULTS = "results"
OUT_DIR = "tables"

TOOL_ORDER = ["Frouros", "River"]

SCENARIOS = {
    "concept": "results_elec2_concept_",
    "injected": "results_elec2_injected_concept_",
}


def _usable(path: str) -> bool:
    """Whether a result file can be read at all (see the note in load)."""
    try:
        with open(path, encoding="utf-8") as fh:
            json.load(fh)
        return True
    except (json.JSONDecodeError, OSError):
        print(f"  skipping unreadable result file: {os.path.basename(path)}")
        return False


def flatten(obj: Any) -> Iterator[dict]:
    if isinstance(obj, dict):
        if "method" in obj and "test_information" in obj:
            yield obj
        else:
            for value in obj.values():
                yield from flatten(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from flatten(value)


def load(prefix: str) -> tuple[dict[tuple[str, str], dict], dict[str, int]]:
    """Newest results file per tool -> {(tool, method): record}, plus split sizes.

    `results_elec2_concept_*` would also glob the injected files, whose stems
    start with `injected_`, so those are filtered out explicitly.
    """
    best: dict[str, tuple[str, str]] = {}
    for path in glob.glob(os.path.join(RESULTS, prefix + "*.json")):
        stem = os.path.basename(path)[len(prefix) : -len(".json")]
        if prefix.endswith("_concept_") and stem.startswith("injected_"):
            continue
        tool, _, timestamp = stem.rpartition("_")
        # An interrupted run leaves a zero-byte JSON behind, and since this
        # takes the newest file per tool it would otherwise become that tool's
        # row and crash on a decode error.
        if (tool not in best or timestamp > best[tool][1]) and _usable(path):
            best[tool] = (path, timestamp)

    records: dict[tuple[str, str], dict] = {}
    sizes: dict[str, int] = {}
    for path, _ in best.values():
        for record in flatten(json.load(open(path, encoding="utf-8"))):
            info = record["test_information"]
            records[(info["framework"], record["method"])] = record
            sizes = {"reference": info["len_reference"], "testing": info["len_testing"]}
    return records, sizes


def verdict_and_index(record: dict | None) -> tuple[str, str]:
    """A concept run's verdict is one boolean for the whole stream, so read it off
    any column; the index is the offset of the first firing, or -- if none."""
    if record is None:
        return "--", "--"
    functional = record.get("functional") or {}
    if not functional:
        return "--", "--"
    flagged = bool(next(iter(functional.values())))
    index = record.get("drift_index")
    return (r"\cmark" if flagged else r"\xmark",
            f"${num(int(index))}$" if index is not None else "--")


def num(value: int) -> str:
    """Thousands-separated for math mode ({,} keeps LaTeX spacing correct)."""
    return f"{value:,}".replace(",", "{,}")


def concept_table() -> str:
    plain, plain_sizes = load(SCENARIOS["concept"])
    injected, injected_sizes = load(SCENARIOS["injected"])

    methods: dict[str, None] = {}
    for _, method in list(plain) + list(injected):
        methods.setdefault(method, None)

    lines = [
        "% Auto-generated -- do not hand-edit. Regenerate via:",
        "%   python3 results/make_elec2_tables.py",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\caption{Electricity (Elec2), \textbf{concept} scenario: every supervised"
        r" concept-drift detector, on the unmodified stream and on the injected positive"
        r" control. Both runs stream one model's 0/1 misclassification sequence"
        rf" (unmodified: reference $n={num(plain_sizes['reference'])}$"
        rf" / testing $n={num(plain_sizes['testing'])}$;"
        rf" injected: $n={num(injected_sizes['reference'])}$"
        rf" / $n={num(injected_sizes['testing'])}$,"
        r" cut from the post-market slice), so a detector returns one verdict for the whole"
        r" stream and no per-column statistic. \emph{Index} is the offset of the first"
        r" firing.}",
        r"\label{tab:elec2-concept-coverage}",
        r"\small",
        # "Statistical Test of Equal Proportions Detection" plus two verdict/index
        # pairs overruns \textwidth -- same fix the French Motor tables use.
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r" &  & \multicolumn{2}{c}{\textbf{Unmodified}} &"
        r" \multicolumn{2}{c}{\textbf{Injected control}} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r"\textbf{Method} & \textbf{Tool} & Drift? & Index & Drift? & Index \\",
        r"\midrule",
    ]
    for method in sorted(methods):
        for tool in TOOL_ORDER:
            if (tool, method) not in plain and (tool, method) not in injected:
                continue
            plain_verdict, plain_index = verdict_and_index(plain.get((tool, method)))
            inj_verdict, inj_index = verdict_and_index(injected.get((tool, method)))
            label = method.replace("&", r"\&")
            lines.append(
                f"{label} & {tool} &"
                f" {plain_verdict} & {plain_index} & {inj_verdict} & {inj_index} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\vspace{2pt}",
        "",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        r"\cmark/\xmark = drift flagged / not flagged; -- = the detector never fired, so it"
        r" has no index. \textbf{Only two of the five frameworks appear at all}: Evidently and"
        r" NannyML register no concept-drift methods (their"
        r" \texttt{online\_cd\_methods}/\texttt{batch\_cd\_methods} are empty), and"
        r" Alibi-Detect's online kernel detectors are P(X) tests, which"
        r" \texttt{dxbench.utils.BaseTestMethod} refuses to run against an error stream --"
        r" it produced no reports in either scenario.",
        "",
        r"\textbf{The index is the first firing only, and the detector is never reset}, so an"
        r" early false alarm hides every later firing. In the injected scenario the true onset"
        r" is row 4{,}108 and every index above falls before it --- but re-running the same"
        r" detectors with a reset after each firing shows 17 of the 18 firing again"
        r" \emph{after} the onset, at a median delay of 96 instances (fastest: Frouros ECDD and"
        r" RDDM at 5, River HDDM-A at 6; slowest: Frouros EDDM at 834). Read this column as time"
        r" to first false alarm, not as detection latency.",
        "",
        r"Frouros's detectors are configured with \texttt{min\_num\_instances=1000}, so index"
        r" 999 is the \emph{earliest} offset at which they may fire. Five of them report"
        r" exactly 999 on the unmodified stream: they were already above threshold when"
        r" calibration ended, which is not the same as locating a change point.",
        r"\end{minipage}",
        "",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    path = os.path.join(OUT_DIR, "tab_elec2_concept_coverage.tex")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(concept_table())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
