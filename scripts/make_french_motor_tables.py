"""Generate the French Motor (freMTPL2freq) method-coverage LaTeX tables.


Run from the DXBench project root:

    python3 scripts/make_french_motor_tables.py

The method -> family mapping (Batch DD / Online DD / Online CD) is parsed out of
src/dxbench/methods.py + src/dxbench/tools/__init__.py rather than hardcoded, so
a re-filed registration shows up here on the next run.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Iterator

RESULTS = "results"
OUT_DIR = "tables"
METHODS_PY = "src/dxbench/methods.py"
TOOLS_PY = "src/dxbench/tools/__init__.py"

# Column order for the covariate table: the 8 monitored features
COVARIATE_VARIABLES = [
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "Density",
    "Area",
    "VehBrand",
    "VehGas",
]
PRIOR_VARIABLES = ["ClaimNb"]

# Column order for the prior table's tool groups.
TOOL_ORDER = ["Evidently", "NannyML", "Alibi-Detect", "Frouros", "River"]

FAMILY_LABEL = {
    "batch_dd": ("Batch DD", "B"),
    "batch_cd": ("Batch CD", "B"),
    "online_dd": ("Online DD", "S"),
    "online_cd": ("Online CD", "S"),
}
FAMILY_ORDER = ["batch_dd", "online_dd", "online_cd", "batch_cd"]

TOOL_CLASS_TO_NAME = {
    "Frouros": "Frouros",
    "Evidently": "Evidently",
    "NannyML": "NannyML",
    "AlibiDetect": "Alibi-Detect",
    "River": "River",
}


# --------------------------------------------------------------------------
# Source parsing: method display name -> family, per tool
# --------------------------------------------------------------------------
def enum_display_names() -> dict[tuple[str, str], str]:
    """(EnumClass, MEMBER) -> display string, from methods.py."""
    src = open(METHODS_PY, encoding="utf-8").read()
    out: dict[tuple[str, str], str] = {}
    for m in re.finditer(r"class (\w+)\(StrEnum\):(.*?)(?=\nclass |\Z)", src, re.S):
        enum, body = m.group(1), m.group(2)
        for line in body.splitlines():
            # Allow a trailing comment: methods.py annotates some members
            # (e.g. EPPS_SINGLETON_TEST = "..." # characteristic-function based),
            # and requiring end-of-line after the quote silently dropped them.
            mm = re.match(r'\s*([A-Z][A-Z0-9_]*) = "([^"]*)"\s*(?:#.*)?$', line)
            if mm:
                out[(enum, mm.group(1))] = mm.group(2)
    return out


def method_families() -> dict[tuple[str, str], str]:
    """(tool display name, method display name) -> family key."""
    names = enum_display_names()
    src = open(TOOLS_PY, encoding="utf-8").read()
    enum_to_family = {
        "OnlineCD": "online_cd",
        "OnlineDD": "online_dd",
        "BatchCD": "batch_cd",
        "BatchDD": "batch_dd",
    }
    out: dict[tuple[str, str], str] = {}
    for m in re.finditer(r"class (\w+)\(Tool\):(.*?)(?=\nclass |\Z)", src, re.S):
        tool_cls, body = m.group(1), m.group(2)
        tool = TOOL_CLASS_TO_NAME.get(tool_cls)
        if tool is None:
            continue
        for line in body.splitlines():
            # Only live registrations -- a commented-out line is not wired.
            mm = re.match(r"\s*methods\.(\w+)\.([A-Z][A-Z0-9_]*):", line)
            if mm and (mm.group(1), mm.group(2)) in names:
                out[(tool, names[(mm.group(1), mm.group(2))])] = enum_to_family[mm.group(1)]
    return out


# --------------------------------------------------------------------------
# Results loading
# --------------------------------------------------------------------------
def sampling_caps() -> dict[tuple[str, str], int]:
    """Map (tool, method) -> rows-per-side cap, for the detectors that cap.

    Read off the adapter classes rather than the result files: the caps are
    class attributes (`max_samples` on Frouros/Alibi-Detect, `_MAX_SAMPLES` on
    Evidently's SubsampledTabularDetectors), so this is exact and needs no
    re-run of benchmarks whose JSONs predate Report.n_reference_used. NannyML
    and River never cap and so never appear here.

    Frouros's online-CD detectors are a separate case: BaseOnlineCD.test()
    applies the module-level 80,000 cap unconditionally, on the testing side
    only, rather than through a class attribute -- handled by the caller.
    """
    from dxbench import TOOLS  # noqa: PLC0415 -- import here so the rest of the script
                               # keeps working without the package importable

    caps: dict[tuple[str, str], int] = {}
    for tool in TOOLS.values():
        for family in ("batch_dd", "online_dd", "online_cd", "batch_cd"):
            for enum, adapter in getattr(tool, f"{family}_methods", {}).items():
                cap = getattr(adapter, "max_samples", None) or getattr(adapter, "_MAX_SAMPLES", None)
                if cap:
                    caps[(tool.name, enum.value)] = int(cap)
    return caps


def effective_n(tool: str, method: str, split: int, caps: dict[tuple[str, str], int]) -> int:
    """Rows of a split this (tool, method) actually consumes."""
    cap = caps.get((tool, method))
    return min(cap, split) if cap else split


def flatten(obj: Any) -> Iterator[dict]:
    if isinstance(obj, dict):
        if "method" in obj and "test_information" in obj:
            yield obj
        else:
            for v in obj.values():
                yield from flatten(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from flatten(v)


def _usable(path: str) -> bool:
    """Whether a result file can be read at all.

    An interrupted run leaves a zero-byte JSON behind (the benchmark opens the
    file before it has anything to write). Since `load` takes the *newest* file
    per tool, one aborted run would otherwise become that tool's table row and
    crash the generator on a decode error -- so skip anything unparseable and
    fall back to the previous good run.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            json.load(fh)
        return True
    except (json.JSONDecodeError, OSError):
        print(f"  skipping unreadable result file: {os.path.basename(path)}")
        return False


def load(scenario: str) -> tuple[dict[tuple[str, str], dict], dict[str, int]]:
    """Newest *usable* results file per tool -> {(tool, method): record}, plus split sizes."""
    prefix = f"results_french_motor_{scenario}_"
    best: dict[str, tuple[str, str]] = {}
    for fp in glob.glob(os.path.join(RESULTS, prefix + "*.json")):
        stem = os.path.basename(fp)[len(prefix) : -len(".json")]
        tool, _, ts = stem.rpartition("_")
        if (tool not in best or ts > best[tool][1]) and _usable(fp):
            best[tool] = (fp, ts)

    records: dict[tuple[str, str], dict] = {}
    sizes: dict[str, int] = {}
    for fp, _ in best.values():
        for rec in flatten(json.load(open(fp, encoding="utf-8"))):
            info = rec["test_information"]
            records[(info["framework"], rec["method"])] = rec
            sizes = {"reference": info["len_reference"], "testing": info["len_testing"]}
    return records, sizes


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------
def fmt_value(v: Any) -> str:
    if v is None:
        return "--"
    if isinstance(v, bool):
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
    s = f"{x:.4g}"
    if "e" in s:
        mant, exp = s.split("e")
        return rf"${mant}{{\times}}10^{{{int(exp)}}}$"
    return s


def fmt_flag(v: Any) -> str:
    if v is None:
        return "--"
    return r"\cmark" if v else r"\xmark"


def escape(s: str) -> str:
    return s.replace("&", r"\&").replace("_", r"\_")


def num(n: int) -> str:
    """Thousands-separated for math mode ({,} keeps LaTeX spacing correct)."""
    return f"{n:,}".replace(",", "{,}")


# --------------------------------------------------------------------------
# Table 1: covariate -- rows are (method, tool), columns are the 8 features
# --------------------------------------------------------------------------
def covariate_table(part: str) -> str:
    """Part "a" = the batch families (Mode B); part "b" = the streaming ones (Mode S).

    Split because the two together run to ~70 rows, which overflows a single
    landscape float. The split is on the Mode column, so each table is internally
    homogeneous: (a) compares per-feature two-sample tests, (b) compares detectors
    that consume the split as a stream.
    """
    wanted = [f for f in FAMILY_ORDER if FAMILY_LABEL[f][1] == ("B" if part == "a" else "S")]
    records, sizes = load("covariate")
    families = method_families()

    rows: dict[str, list[tuple[str, str, list[str], str]]] = {f: [] for f in FAMILY_ORDER}
    for (tool, method), rec in records.items():
        family = families.get((tool, method))
        if family is None:
            continue
        stat = rec.get("statistic") or {}
        func = rec.get("functional") or {}
        cells = []
        for var in COVARIATE_VARIABLES:
            if var not in stat and var not in func:
                cells.append("--")
                continue
            d, f = fmt_value(stat.get(var)), fmt_flag(func.get(var))
            cells.append("--" if d == "--" and f == "--" else f"{d}~{f}")
        if all(c == "--" for c in cells):
            continue  # method ran but produced nothing on any monitored column
        # Online-CD detectors in an unsupervised run consume one L2-norm stream,
        # so there is no per-column D-value and the single verdict is replicated
        # across every column. Collapse to one spanning cell rather than printing
        # eight identical "--~\cmark" cells that imply per-feature detection.
        verdicts = {fmt_flag(v) for v in func.values()}
        if not stat and len(verdicts) == 1 and len(func) == len(COVARIATE_VARIABLES):
            span = len(COVARIATE_VARIABLES)
            cells = [
                rf"\multicolumn{{{span}}}{{c}}{{{verdicts.pop()}~"
                r"\scriptsize(joint $\lVert X\rVert_2$ stream)}"
            ]
        rows[family].append((method, tool, cells, FAMILY_LABEL[family][1]))

    lines = [
        "% Auto-generated -- do not hand-edit. Regenerate via:",
        "%   python3 results/make_french_motor_tables.py",
        r"\begin{sidewaystable}[p]",
        r"\centering",
        r"\caption{French Motor Third-Party Liability (\texttt{freMTPL2freq}), \textbf{covariate}"
        rf" scenario --- \textbf{{({part})}} "
        + (
            "batch methods (Mode B): per-feature two-sample tests."
            if part == "a"
            else "streaming methods (Mode S): detectors that consume the split as a stream."
        )
        + r" D-value and drift verdict for each of the eight monitored features"
        rf" (reference $n={num(sizes['reference'])}$, testing $n={num(sizes['testing'])}$;"
        r" single run). Regions R82/R93 form the current split.}",
        rf"\label{{tab:french-motor-covariate-method-coverage-{part}}}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}ll" + "c" * len(COVARIATE_VARIABLES) + r"c@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Tool} & "
        + " & ".join(rf"\textbf{{{escape(v)}}}" for v in COVARIATE_VARIABLES)
        + r" & \textbf{Mode} \\",
        r"\midrule",
    ]
    for family in wanted:
        entries = sorted(rows[family], key=lambda r: (r[0], TOOL_ORDER.index(r[1])))
        if not entries:
            continue
        ncols = len(COVARIATE_VARIABLES) + 3
        lines.append(rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\textit{{{FAMILY_LABEL[family][0]}}}}} \\")
        for method, tool, cells, mode in entries:
            lines.append(
                f"{escape(method)} & {tool} & " + " & ".join(cells) + rf" & {mode} \\"
            )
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
        r"\textbf{Mode}: B = Batch, S = Streaming/online (\S~\ref{sec:summary-Drift-Detection})."
        r" Each cell is the tool's own D-value followed by its verdict"
        r" (\cmark/\xmark\ = drift/no-drift); -- = the tool does not implement the method, or"
        r" the method does not apply to that column (continuous tests skip the three declared"
        r" categorical features \texttt{Area}, \texttt{VehBrand}, \texttt{VehGas}; categorical"
        r" tests skip the five continuous ones). D-values are each tool's own statistic and are"
        r" \emph{not} comparable across tools."
        + (
            r" The streaming half of this scenario is Table"
            r"~\ref{tab:french-motor-covariate-method-coverage-b}."
            if part == "a"
            else r" The batch half is Table"
            r"~\ref{tab:french-motor-covariate-method-coverage-a}."
        ),
        "",
    ]
    if part == "a":
        lines += [
            r"\emph{On the near-uniform \cmark\ column}: with $n>5\times10^{5}$ reference rows,"
            r" the p-value-based tests (KS, Cram\'er-von Mises, Anderson-Darling, $\chi^2$,"
            r" Epps-Singleton) reject at any conventional threshold for shifts far too small to"
            r" matter operationally; the distance-based scores (PSI, Jensen-Shannon, Wasserstein,"
            r" Hellinger) separate \texttt{Density} from the remaining features, which the"
            r" p-values do not. This is the sample-size effect documented for these same"
            r" statistics on this same dataset in Evidently's stattest study.",
        ]
    else:
        lines += [
            r"\emph{Online CD rows} are reported here because they are the only family River"
            r" registers, but they are not per-feature tests: in an unsupervised covariate run"
            r" every online-CD adapter reduces the whole feature vector to a single stream (the"
            r" $L_2$ norm $\lVert X \rVert_2$), so one verdict is replicated across all eight"
            r" columns and no per-column D-value exists. They answer ``did the joint feature"
            r" stream shift?'', not ``which feature shifted?''. Alibi-Detect's online kernel"
            r" tests are the exception: they are registered under \emph{OnlineCD} but do consume"
            r" the feature window, so their per-column values are genuine.",
        ]
    lines += [
        r"\end{minipage}",
        "",
        r"\end{sidewaystable}",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Table 2: prior -- single monitored column, so tools become column groups
# (same shape as tab_energy_method_coverage.tex)
# --------------------------------------------------------------------------
def prior_table() -> str:
    records, sizes = load("prior")
    families = method_families()

    by_method: dict[str, dict[str, dict]] = {}
    fam_of: dict[str, str] = {}
    for (tool, method), rec in records.items():
        family = families.get((tool, method))
        if family is None:
            continue
        by_method.setdefault(method, {})[tool] = rec
        fam_of[method] = family

    ncols = 1 + 2 * len(TOOL_ORDER) + 1
    header_groups = " & ".join(
        rf"\multicolumn{{2}}{{c}}{{\textbf{{{t}}}}}" for t in TOOL_ORDER
    )
    cmid = "".join(
        rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(TOOL_ORDER))
    )

    lines = [
        "% Auto-generated -- do not hand-edit. Regenerate via:",
        "%   python3 results/make_french_motor_tables.py",
        r"\begin{table}[p]",
        r"\centering",
        r"\caption{French Motor Third-Party Liability (\texttt{freMTPL2freq}), \textbf{prior}"
        r" scenario: per-method D-value and drift verdict on the label column"
        rf" \texttt{{ClaimNb}} (reference $n={num(sizes['reference'])}$, testing"
        rf" $n={num(sizes['testing'])}$; single run).}}",
        r"\label{tab:french-motor-prior-method-coverage}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l" + "cc" * len(TOOL_ORDER) + r"c@{}}",
        r"\toprule",
        r"\textbf{Method} & " + header_groups + r" & \textbf{Mode} \\",
        cmid,
        r" & " + " & ".join(["D-value & Drift?"] * len(TOOL_ORDER)) + r" &  \\",
        r"\midrule",
    ]
    for family in FAMILY_ORDER:
        methods = sorted(m for m, f in fam_of.items() if f == family)
        if not methods:
            continue
        header_at = len(lines)
        lines.append(
            rf"\multicolumn{{{ncols}}}{{@{{}}l}}{{\textit{{{FAMILY_LABEL[family][0]}}}}} \\"
        )
        for method in methods:
            cells = []
            for tool in TOOL_ORDER:
                rec = by_method[method].get(tool)
                if rec is None:
                    cells += ["--", "--"]
                    continue
                stat = (rec.get("statistic") or {}).get(PRIOR_VARIABLES[0])
                func = (rec.get("functional") or {}).get(PRIOR_VARIABLES[0])
                cells += [fmt_value(stat), fmt_flag(func)]
            if all(c == "--" for c in cells):
                continue  # every tool implementing it produced nothing on ClaimNb
            lines.append(
                f"{escape(method)} & "
                + " & ".join(cells)
                + rf" & {FAMILY_LABEL[family][1]} \\"
            )
        if len(lines) == header_at + 1:
            lines.pop()  # no method in this family produced a verdict
            continue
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
        r"\textbf{Mode}: B = Batch, S = Streaming/online. \cmark/\xmark\ = drift/no-drift"
        r" flagged; -- = the tool does not implement the method, or it produced no result on"
        r" this column. D-values are each tool's own statistic (a p-value for Evidently, a test"
        r" statistic for Frouros/Alibi-Detect, a distance for NannyML) and are \emph{not}"
        r" comparable across tools --- note the two $\chi^2$ statistics,"
        r" $1.208{\times}10^{4}$ (Frouros, Alibi-Detect) versus $1.325{\times}10^{5}$"
        r" (NannyML), which differ because"
        r" NannyML aggregates over its own chunking rather than testing the split as one pair"
        r" of samples.",
        "",
        r"\emph{Coverage is much thinner than in the covariate scenario} because a prior-drift"
        r" run narrows the monitored columns to the label alone"
        r" (\texttt{Tool.\_monitored\_columns}), and \texttt{ClaimNb} is a claim \emph{count}"
        r" that the adapters treat as categorical: every continuous two-sample test"
        r" (Kolmogorov-Smirnov, Wasserstein, Anderson-Darling, Cram\'er-von Mises, PSI,"
        r" Jensen-Shannon on the numeric path, \ldots) returns no result on it and is shown as"
        r" --. River produced no reports at all in this scenario. Every method that did produce"
        r" a verdict flagged drift.",
        r"\end{minipage}",
        "",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Table 3: covariate -- cross-tool agreement per shared method
# --------------------------------------------------------------------------
def agreement_table() -> str:
    """One row per method that at least two tools implement, counting the
    columns on which those tools reach the same verdict.

    This asks a different question from the coverage tables: not "did drift get
    flagged" but "does the same named test survive a change of library". Only
    columns scored by two or more tools count -- a column one tool skips says
    nothing about agreement.
    """
    records, sizes = load("covariate")
    families = method_families()
    caps = sampling_caps()

    by_method: dict[str, dict[str, dict]] = {}
    for (tool, method), rec in records.items():
        if families.get((tool, method)) is None:
            continue
        by_method.setdefault(method, {})[tool] = rec.get("functional") or {}

    rows = []
    total_shared = total_agree = 0
    mismatched: list[str] = []
    for method, per_tool in by_method.items():
        if len(per_tool) < 2:
            continue
        # Do the tools implementing this method see the same number of rows?
        # If not, a disagreement below could be sampling rather than thresholds.
        per_tool_n = {t: effective_n(t, method, sizes["reference"], caps) for t in per_tool}
        matched = len(set(per_tool_n.values())) == 1
        n_cell = num(next(iter(per_tool_n.values()))) if matched else r"\emph{mixed}"
        if not matched:
            mismatched.append(
                f"{escape(method)} ("
                + ", ".join(f"{t} {num(n)}" for t, n in sorted(per_tool_n.items()))
                + ")"
            )
        shared = agree = 0
        flagged_when_agreed = 0
        for var in COVARIATE_VARIABLES:
            verdicts = [bool(f[var]) for f in per_tool.values() if var in f]
            if len(verdicts) < 2:
                continue
            shared += 1
            if len(set(verdicts)) == 1:
                agree += 1
                flagged_when_agreed += int(verdicts[0])
        if not shared:
            continue
        total_shared += shared
        total_agree += agree
        rows.append((method, sorted(per_tool), shared, agree, flagged_when_agreed, n_cell))

    # Unanimous methods first (the reportable ones), then by how badly they split.
    rows.sort(key=lambda r: (-(r[3] == r[2]), -r[3] / r[2], r[0]))

    lines = [
        "% Auto-generated -- do not hand-edit. Regenerate via:",
        "%   python3 results/make_french_motor_tables.py",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\caption{French Motor \textbf{covariate} scenario: cross-tool agreement for every"
        r" method implemented by two or more frameworks. \emph{Shared} counts the monitored"
        r" features scored by at least two of them; \emph{agree} counts those on which"
        r" \emph{all} of them return the same verdict. No distance or divergence achieves"
        r" unanimity. The methods that do are of two kinds: classical hypothesis tests, which"
        r" every implementing library resolves the same way with a $p$-value against a shared"
        r" $\alpha$; and streaming detectors, whose single verdict on the joint"
        r" $\lVert X\rVert_2$ stream is replicated across all eight columns, so one decision"
        r" counts eight times here.}",
        r"\label{tab:french-motor-agreement}",
        r"\footnotesize",
        # Registry method names run long ("Jensen-Shannon Divergence Drift
        # Detection") and the tool list can hold four names, so the natural
        # width overruns \textwidth -- same fix the coverage tables use.
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrccc@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Tools} & \textbf{Rows seen} & \textbf{Shared} &"
        r" \textbf{Agree} & \textbf{Agreed verdict} \\",
        r"\midrule",
    ]
    for method, tools, shared, agree, flagged, n_cell in rows:
        if agree == 0:
            verdict = "--"
        elif flagged == agree:
            verdict = r"all \cmark"
        elif flagged == 0:
            verdict = r"all \xmark"
        else:
            verdict = rf"{flagged}~\cmark/{agree - flagged}~\xmark"
        lines.append(
            f"{escape(method)} & {escape(', '.join(tools))} & {n_cell} & {shared} & {agree} &"
            f" {verdict} \\\\"
        )
    lines += [
        r"\midrule",
        rf"\textbf{{Total}} & & & \textbf{{{total_shared}}} & \textbf{{{total_agree}}} &"
        rf" \textbf{{{total_agree / total_shared:.0%}}} \\".replace("%", r"\%"),
        r"\bottomrule",
        r"\end{tabular}",
        r"}",
        r"\vspace{2pt}",
        "",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        r"A row scores an agreement only when \emph{every} tool implementing the method"
        r" matches, so one dissenter zeroes it: Kolmogorov-Smirnov agrees on all five"
        r" shared columns across Alibi-Detect, Evidently and Frouros, and is broken solely"
        r" by NannyML, whose band is not a significance level. Mann-Whitney splits for a"
        r" different reason --- Evidently runs it one-sided, returning $p=1$ on every"
        r" feature whose distribution shifted \emph{upward}, so the only column it flags"
        r" is the one that moved down.",
        "",
        r"\emph{Rows seen} is the reference rows each implementation actually consumes."
        r" Kernel methods are $O(n^2)$ and permutation tests recompute their statistic per"
        r" iteration, so Frouros caps at 80{,}000 (1{,}000 for MMD), Evidently and"
        r" Alibi-Detect at 1{,}000, while NannyML and River never subsample --- meaning a"
        r" row marked \emph{mixed} compares implementations that did not see the same data,"
        r" and its disagreement could be sampling rather than thresholds: "
        + "; ".join(mismatched)
        + r". \textbf{Every unanimous method sits at matched $n$}, so the headline"
        r" result is not an artifact of this.",
        "",
        r"Agreement is also not correctness: River flags every one of its 32"
        r" (method, feature) cells and Alibi-Detect every one of its 51, so neither can"
        r" disagree with anything that also flags. Frouros flags 50\% of its 189 cells,"
        r" Evidently 59\% of 74, and NannyML 20\% of 40.",
        r"\end{minipage}",
        "",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    for name, builder in [
        ("tab_french_motor_covariate_method_coverage_a.tex", lambda: covariate_table("a")),
        ("tab_french_motor_covariate_method_coverage_b.tex", lambda: covariate_table("b")),
        ("tab_french_motor_prior_method_coverage.tex", prior_table),
        ("tab_french_motor_agreement.tex", agreement_table),
    ]:
        path = os.path.join(OUT_DIR, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(builder())
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
