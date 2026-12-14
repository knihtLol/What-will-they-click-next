"""Render the short evidence-scoped final report from recorded results and SVG plots.

Uses only the standard library plus the system ``ps2pdf`` utility. The SVG
converter intentionally handles the rect/line/text primitives emitted by this
project's plot scripts.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ps_string(value: str) -> str:
    safe = value.encode("ascii", "replace").decode("ascii")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def svg_to_postscript(source: Path) -> str:
    root = ET.parse(source).getroot()
    _, _, view_w, view_h = map(float, root.attrib["viewBox"].split())
    sx, sy = 920 / view_w, 520 / view_h
    commands: list[str] = []

    def rgb(value: str | None) -> str:
        if value == "white":
            return "1 1 1"
        if value and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            channels = [int(value[i : i + 2], 16) / 255 for i in (1, 3, 5)]
            return " ".join(f"{channel:.4f}" for channel in channels)
        if value == "#333":
            return "0.2 0.2 0.2"
        return "0 0 0"

    for element in root:
        tag, attrs = element.tag.split("}")[-1], element.attrib
        if tag == "rect":
            x, y = float(attrs.get("x", 0)) * sx, float(attrs.get("y", 0)) * sy
            raw_w, raw_h = attrs.get("width", "100%"), attrs.get("height", "100%")
            w = float(raw_w[:-1]) * view_w / 100 if raw_w.endswith("%") else float(raw_w) * sx
            h = float(raw_h[:-1]) * view_h / 100 if raw_h.endswith("%") else float(raw_h) * sy
            commands += [rgb(attrs.get("fill")) + " setrgbcolor", f"{x:.2f} {520-y-h:.2f} {w:.2f} {h:.2f} rectfill"]
        elif tag == "line":
            x1, y1 = float(attrs["x1"]) * sx, 520 - float(attrs["y1"]) * sy
            x2, y2 = float(attrs["x2"]) * sx, 520 - float(attrs["y2"]) * sy
            commands += [rgb(attrs.get("stroke")) + " setrgbcolor", f"{x1:.2f} {y1:.2f} moveto {x2:.2f} {y2:.2f} lineto stroke"]
        elif tag == "text":
            x, y = float(attrs["x"]) * sx, 520 - float(attrs["y"]) * sy
            size = float(attrs.get("font-size", 12)) * sy
            label = "".join(element.itertext()).replace("·", "-").replace("±", "+/-").replace("–", "-").replace("−", "-")
            anchor = attrs.get("text-anchor", "start")
            font = "Helvetica-Bold" if attrs.get("font-weight") == "bold" else "Helvetica"
            commands += ["0 0 0 setrgbcolor", f"/{font} findfont {size:.2f} scalefont setfont", f"{x:.2f} {y:.2f} moveto"]
            if anchor == "middle":
                commands.append(f"({ps_string(label)}) dup stringwidth pop -2 div 0 rmoveto")
            elif anchor == "end":
                commands.append(f"({ps_string(label)}) dup stringwidth pop neg 0 rmoveto")
            commands.append(f"({ps_string(label)}) show")
    return "\n".join(commands)


class ReportPage:
    def __init__(self, commands: list[str]):
        self.commands = commands
        self.y = 755.0

    def text(self, value: str, *, size: int = 9, bold: bool = False, x: int = 42, step: float = 12) -> None:
        font = "Helvetica-Bold" if bold else "Helvetica"
        self.commands += [f"/{font} findfont {size} scalefont setfont", f"{x} {self.y:.1f} moveto ({ps_string(value)}) show"]
        self.y -= step

    def paragraph(self, value: str, *, size: int = 9, width: int = 105, step: float = 11.5) -> None:
        for row in textwrap.wrap(value, width=width):
            self.text(row, size=size, step=step)
        self.y -= 3

    def chart(self, eps: str, x: int, bottom: int, width: int, height: int) -> None:
        self.commands += [f"gsave {x} {bottom} translate {width/920:.6f} {height/520:.6f} scale", eps, "grestore"]


def main() -> None:
    output = ROOT / "FINAL_REPORT.pdf"
    summary = json.loads((ROOT / "results/tables/summary.json").read_text(encoding="utf-8"))
    readiness = json.loads((ROOT / "results/tables/submission_readiness.json").read_text(encoding="utf-8"))
    plots = [
        ROOT / "results/plots" / name
        for name in ("hr_10.svg", "ndcg_10.svg", "training_seconds.svg", "latency_ms.svg", "memory_peak_rss_mb.svg")
    ] + [ROOT / "results/plots/assignment" / name for name in (
        "experiment2_session_length.svg", "experiment3_shuffle_overlap.svg", "experiment6_cold_start.svg")]

    with tempfile.TemporaryDirectory(prefix="project5-report-") as temp_name:
        temp = Path(temp_name)
        eps_by_stem: dict[str, str] = {}
        for plot in plots:
            if plot.exists():
                eps_by_stem[plot.stem] = svg_to_postscript(plot)

        commands = ["%!PS-Adobe-3.0", "%%Pages: 3", "<< /PageSize [612 792] >> setpagedevice"]

        page = ReportPage(commands)
        page.text("What Will They Click Next?", size=19, bold=True, step=23)
        page.text("Project 5 execution report - 14 December 2026", size=10, bold=True, step=18)
        page.text("EVIDENCE SCOPE: SYNTHETIC FIXTURE ONLY. NO REAL-DATA EXPERIMENT WAS RUN.", size=9, bold=True, step=17)
        page.text("Objective and implementation", size=12, bold=True, step=16)
        page.paragraph("Compare Most Popular, item-kNN, session-kNN, GRU, LSTM and Transformer for next-item recommendation. YAML selects the recommender, session input, scoring method and item-vector strategy. The code includes data loading, sessionization, temporal splitting, training/evaluation, metrics and experiment helpers.")
        page.paragraph("RetailRocket preprocessing retains view events and starts a new visitor session after 30 minutes of inactivity. MovieLens preprocessing orders user histories by timestamp and retains ratings as ratings, never clicks. A category metadata loader now validates RetailRocket category assignments against the category tree and respects a training-time cutoff; a PCA map command is available but cannot run without the dataset, trained vectors and plotting dependencies.")
        page.text("Data and compute status", size=12, bold=True, step=16)
        page.paragraph("No raw data files were found. KaggleHub credentials were available, but the RetailRocket API request failed DNS resolution at api.kaggle.com; GroupLens DNS also failed. Environment: Python 3.11.17, 14 CPU cores, 14.6 GiB RAM, no visible NVIDIA GPU. PyTorch, NumPy, PySpark, hnswlib, SciPy, scikit-learn and Matplotlib are unavailable; package installation is blocked by DNS.")
        page.paragraph("The only fixture has 30 synthetic sessions, 120 interactions, 12 synthetic items and length-four sequences. The 18 recorded runs comprise three baselines x three seeds x two evaluation protocols. There are zero observed-data or neural runs.")
        page.text("Synthetic strict-time smoke results (three seeds)", size=12, bold=True, step=16)
        page.text("Model          HR@10 mean +/- SD    NDCG@10 mean +/- SD    Fit s      Latency ms     RSS MB", size=8, bold=True)
        for row in summary:
            model = row["config"].split("/")[-1].replace(".yaml", "")[:12]
            page.text(f"{model:<13} {row['hr@10_mean']:.3f} +/- {row['hr@10_std']:.3f}       {row['ndcg@10_mean']:.3f} +/- {row['ndcg@10_std']:.3f}        {row['training_seconds_mean']:.6f}  {row['latency_ms_mean']:.5f}       {row['memory_peak_rss_mb_mean']:.2f}", size=7.4, step=10)
        for model in ("GRU", "LSTM", "Transformer"):
            page.text(f"{model:<13} NOT RUN - PyTorch unavailable", size=7.4, step=10)
        page.paragraph("Copied from the recorded aggregate table; these values validate only the small fixture. Top-10 covers most of its 12-item catalog, RSS is process-wide, and these measurements do not test 1M-item latency.", size=8)
        commands.append("showpage")

        page = ReportPage(commands)
        page.text("Recorded synthetic plots", size=15, bold=True, step=20)
        page.paragraph("Generated from recorded synthetic baseline results only. No neural model appears in these charts.")
        for stem, title, x, bottom in [
            ("hr_10", "HR@10", 42, 510), ("ndcg_10", "NDCG@10", 320, 510),
            ("training_seconds", "Training time", 42, 330), ("latency_ms", "Inference latency", 320, 330),
            ("memory_peak_rss_mb", "Process RSS (includes interpreter/data)", 181, 130),
        ]:
            if stem in eps_by_stem:
                page.chart(eps_by_stem[stem], x, bottom, 250, 141)
        commands.append("showpage")

        page = ReportPage(commands)
        page.text("Answers to the seven research questions", size=14, bold=True, step=20)
        answers = [
            "1. Neural versus traditional: blocked; PyTorch is absent and no observed data is present.",
            "2. Session length: buckets now use original full session length; the fixture contains only length-four sessions, so no crossover can be assessed.",
            "3. Shuffle click order: synthetic probe exists, but real order sensitivity is unanswered.",
            "4. GRU output neighbours: blocked; no trained GRU or checkpoint exists.",
            "5. 1M-item HNSW: blocked; NumPy/hnswlib absent. Recall, latency and memory are unknown.",
            "6. Cold start: interaction-only models have no learned signal for a new unseen item.",
            "7. Evaluation protocol: both run for synthetic baselines only; no real ranking conclusion.",
        ]
        for answer in answers:
            page.paragraph(answer, size=8.4, width=102, step=10.5)
        page.text("Synthetic assignment probes", size=10, bold=True, step=13)
        for stem, title, x in [("experiment2_session_length", "Length", 42),
                               ("experiment3_shuffle_overlap", "Shuffle", 235),
                               ("experiment6_cold_start", "Cold start", 428)]:
            if stem in eps_by_stem:
                page.chart(eps_by_stem[stem], x, 436, 175, 99)
        page.y = 420
        page.text("Limitations and conclusion", size=11, bold=True, step=15)
        page.paragraph("Neural architectures, scorer/vector alternatives, Spark and HNSW exist in source/configuration but are not runtime-validated. The category-colored PCA command and validated category join are implemented, but no map can be generated without real metadata, trained vectors and plotting dependencies. The 20 ms target and 1M-catalog performance are unmeasured. This is a reproducible implementation scaffold with baseline synthetic checks, not a complete empirical submission.", size=8.4, width=105, step=10.5)
        page.paragraph("Validation: compilation passed; 27 unit/integration tests, 19 passed and 8 skipped for unavailable optional dependencies. See IMPLEMENTATION_STATUS.md for requirement evidence, README.md for reproduction commands and results/tables/submission_readiness.json for the environment/provenance audit.", size=8.4, width=105, step=10.5)
        commands.append("showpage")
        commands.append("%%EOF")

        ps_path = temp / "report.ps"
        ps_path.write_text("\n".join(commands), encoding="ascii")
        subprocess.run(["ps2pdf", str(ps_path), str(output)], check=True)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
