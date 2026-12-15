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
    value = (value.replace("±", "+/-").replace("–", "-").replace("—", "-").replace("·", "-")
             .replace("×", "x").replace("’", "'").replace("–", "-"))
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
    assignment = json.loads((ROOT / "results/tables/assignment_experiments.json").read_text(encoding="utf-8"))
    plots = [ROOT / "results/plots/assignment" / name for name in (
        "experiment1_ndcg10.svg", "experiment2_session_length.svg", "experiment3_shuffle_overlap.svg",
        "experiment6_cold_start.svg")]

    with tempfile.TemporaryDirectory(prefix="project5-report-") as temp_name:
        temp = Path(temp_name)
        eps_by_stem: dict[str, str] = {}
        for plot in plots:
            if plot.exists():
                eps_by_stem[plot.stem] = svg_to_postscript(plot)

        commands = ["%!PS-Adobe-3.0", "%%Pages: 4", "<< /PageSize [612 792] >> setpagedevice"]
        strict = {Path(row["config"]).stem: row for row in summary}
        models = ["most_popular", "item_knn", "session_knn", "gru", "lstm", "transformer"]

        # Page 1: research question, data, evaluation, full model table.
        page = ReportPage(commands)
        page.text("What Will They Click Next?", size=18, bold=True, step=21)
        page.text("Session recommenders vs. item similarity | Research report | 14 Dec 2026", size=9, step=14)
        page.text("Evidence scope: synthetic fixture only; no observed RetailRocket/MovieLens result.", size=8.2, bold=True, step=15)
        page.text("Objective and experimental design", size=11, bold=True, step=14)
        page.paragraph("The study compares Most Popular, item-kNN, session-kNN, GRU, LSTM and Transformer next-item recommenders. YAML selects the recommender, session input, neural scorer and item vectors. RetailRocket preparation retains timestamp-ordered views and splits a visitor after 30 minutes idle; MovieLens ratings remain ratings. A raw RetailRocket-shaped events.csv is present but unprepared; its stream preflight found 2,756,101 rows, including 2,664,312 views, 1,407,580 visitors, 235,061 items and zero invalid IDs/timestamps. Exact duplicates/session count were not measured. MovieLens is absent.", size=8, width=110, step=9.5)
        page.paragraph("Available evidence is a 30-session, 120-interaction, 12-item synthetic fixture (all sessions length four). Three seeds (42/43/44) and both strict-time and leave-last-out protocols were run for the three baselines. HR@10/NDCG@10 use held-out targets; latency is warm model recommendation time. Fit time is seconds; RSS is process-wide.", size=8, width=110, step=9.5)
        page.text("Model comparison — synthetic strict-time only", size=10, bold=True, step=13)
        page.text("Model          HR@10 mean±SD     NDCG@10 mean±SD     Fit seconds       Latency ms", size=7.3, bold=True, step=11)
        display = {"most_popular":"Most Popular", "item_knn":"Item-kNN", "session_knn":"Session-kNN",
                   "gru":"GRU", "lstm":"LSTM", "transformer":"Transformer"}
        for key in models:
            row = strict.get(key)
            if row:
                values = (f"{row['hr@10_mean']:.3f}±{row['hr@10_std']:.3f}",
                          f"{row['ndcg@10_mean']:.3f}±{row['ndcg@10_std']:.3f}",
                          f"{row['training_seconds_mean']:.6f}±{row['training_seconds_std']:.6f}",
                          f"{row['latency_ms_mean']:.5f}±{row['latency_ms_std']:.5f}")
            else:
                values = ("Not run", "Not run", "Not run", "Not run")
            page.text(f"{display[key]:<15} {values[0]:<17} {values[1]:<20} {values[2]:<20} {values[3]}", size=7.1, step=10)
        page.paragraph("The catalog is so small that top-10 covers most candidates; these scores and timings are smoke evidence, not general performance estimates. No conclusion about neural gains or 20 ms serving is available.", size=7.8, width=110, step=9)
        commands.append("showpage")

        # Page 2: session and order behavior; representation analyses remain explicitly unavailable.
        page = ReportPage(commands)
        page.text("Sequence behavior and learned representations", size=14, bold=True, step=18)
        page.paragraph("Length buckets use original full session length. All fixture sessions are length four, so no short/long-session comparison or crossover can be inferred. The generated length chart shows only the occupied 3–5 bucket.", size=8.6, width=108, step=10)
        page.paragraph("Shuffling within strict-time test prefixes left baseline HR@10 at 0.960. Most Popular and Session-kNN also kept NDCG@10 unchanged (0.658 and 0.871); Item-kNN NDCG fell from 0.826 to 0.738±0.015, while top-k set overlap was 1.0. This fixture suggests that item order can alter Item-kNN ranking scores, but is too small to support a general sequence-sensitivity claim.", size=8.6, width=108, step=10)
        page.paragraph("GRU output-vector neighbors are implemented for up to five known query items, but no GRU was trained. No item-neighbor values or metadata interpretation are available. The Transformer uses learned positions, causal/padding masks; an attention extraction hook and plot command were added but no attention weights were generated. Attention weights, if produced, are descriptive model internals rather than causal explanations.", size=8.6, width=108, step=10)
        for stem, x, bottom in [("experiment2_session_length", 65, 360), ("experiment3_shuffle_overlap", 65, 175)]:
            if stem in eps_by_stem:
                page.chart(eps_by_stem[stem], x, bottom, 480, 145)
        page.text("All recorded values are synthetic. See assignment_experiments.json for per-seed metrics.", size=8, x=42, step=12)
        commands.append("showpage")

        # Page 3: scalability, cold-start and protocol sensitivity.
        page = ReportPage(commands)
        page.text("Scalability and evaluation robustness", size=14, bold=True, step=18)
        page.text("Approximate retrieval", size=10, bold=True, step=13)
        page.paragraph("No exact/HNSW benchmark ran because NumPy and hnswlib are unavailable. Recall@10, median/P95 latency, build time, memory and speed-up are unknown at every catalog size, including one million items. The under-20-ms requirement is unverified; no synthetic catalog performance is substituted for a measured benchmark.", size=8.4, width=108, step=9.8)
        page.text("Cold-start", size=10, bold=True, step=13)
        page.paragraph("All six configured recommenders use interaction-derived catalog evidence. A new item absent from training has no popularity count, co-occurrence neighbors, session evidence or learned output vector. The synthetic probe reports it as unrecommendable without metadata/content features. Content-based cold-start is outside the current implementation.", size=8.4, width=108, step=9.8)
        page.text("Protocol comparison - three-seed synthetic means +/- SD", size=10, bold=True, step=13)
        page.text("Model        Strict HR@10       LLO HR@10       Strict NDCG@10      LLO NDCG@10", size=7.1, bold=True, step=10)
        protocol_rows = {(row["model"], row["protocol"]): row for row in assignment["summary"]}
        for key, label in (("most_popular", "Most Popular"), ("item_knn", "Item-kNN"), ("session_knn", "Session-kNN")):
            strict_row = protocol_rows[(key, "strict_time")]
            llo_row = protocol_rows[(key, "leave_last_out")]
            page.text(f"{label:<13} {strict_row['hr@10_mean']:.3f}+/-{strict_row['hr@10_std']:.3f}     "
                      f"{llo_row['hr@10_mean']:.3f}+/-{llo_row['hr@10_std']:.3f}     "
                      f"{strict_row['ndcg@10_mean']:.3f}+/-{strict_row['ndcg@10_std']:.3f}      "
                      f"{llo_row['ndcg@10_mean']:.3f}+/-{llo_row['ndcg@10_std']:.3f}", size=7, step=9)
        page.paragraph("The global time cut and per-session final-item holdout create different histories and targets. On this fixture, strict-time NDCG ranks Session-kNN > Item-kNN > Most Popular; leave-last-out ties both kNN models. This ranking shift is fixture-specific.", size=8.2, width=108, step=9.5)
        page.paragraph("RetailRocket category assignments can be validated against the category tree in code, with a train-time cutoff. No metadata files, trained vectors, or plotting stack were available, so the category PCA map does not exist. Neither does a Transformer attention visualization.", size=8.4, width=108, step=9.8)
        if "experiment1_ndcg10" in eps_by_stem:
            page.chart(eps_by_stem["experiment1_ndcg10"], 60, 80, 490, 250)
        commands.append("showpage")

        # Page 4: scientific discussion, limitations and reproducibility.
        page = ReportPage(commands)
        page.text("Discussion and conclusion", size=15, bold=True, step=20)
        page.paragraph("Within the synthetic fixture, item/session similarity ranks held-out targets better than global popularity under strict-time NDCG; session-kNN has the highest measured latency among these three baselines. The protocol comparison changes the apparent ranking, illustrating evaluation bias from different history and target construction. Shuffling only changed Item-kNN's ranking metric in this fixture, consistent with implementation details rather than a broad behavioral finding.", size=9, width=103, step=11)
        page.paragraph("The implementation includes GRU/LSTM/Transformer next-item cross-entropy training, output/tied/co-occurrence vectors, full softmax/exact/HNSW scoring, Spark preparation, category PCA and Transformer attention extraction. Those paths have not been runtime-validated here. The machine has Python 3.11.17, 14 logical CPU cores, about 14.6 GiB RAM and no visible GPU. The raw RetailRocket event file is present but unprepared; MovieLens is absent. Numerical package installation and prior data downloads failed on DNS resolution.", size=9, width=103, step=11)
        page.paragraph("Consequently, neural comparisons, long-history results, embedding semantics, million-item scalability, category structure and attention behavior remain unanswered. Three-seed baseline metrics and timing are reproducible only for the synthetic fixture. They must not be reported as RetailRocket/MovieLens findings.", size=9, width=103, step=11)
        page.text("Reproduction and validation", size=11, bold=True, step=15)
        page.paragraph("Run scripts/make_synthetic_data.py, scripts/run_assignment_experiments.py with the three baseline YAML files, then scripts/plot_assignment_experiments.py and scripts/generate_results.py. Raw runs are in results/tables/assignment_experiments.json and results/logs/seed_metrics.jsonl. Compilation passed; the latest unittest run had 35 tests, 27 passed and 8 skipped for unavailable optional dependencies.", size=8.8, width=103, step=10.5)
        page.paragraph("Conclusion: the project provides a modular, partially exercised pipeline, not a completed empirical comparison. Dataset access and dependency installation are prerequisites for the assignment's central neural, HNSW and metadata findings. No 20 ms or real-data claim is made.", size=9, width=103, step=11)
        commands.append("showpage")
        commands.append("%%EOF")

        ps_path = temp / "report.ps"
        ps_path.write_text("\n".join(commands), encoding="ascii")
        subprocess.run(["ps2pdf", str(ps_path), str(output)], check=True)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
