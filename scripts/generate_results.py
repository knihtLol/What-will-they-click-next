"""Aggregate recorded runs and draw an HR/NDCG/latency summary."""
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean, stdev


def write_svg_chart(rows, metric, output_path, dataset_label, display_label=None):
    width, height = 920, 520
    left, right, top, bottom = 100, 40, 55, 115
    plot_height = height - top - bottom
    maximum = max((row[metric + "_mean"] + (row[metric + "_std"] or 0)
                   for row in rows if row[metric + "_mean"] is not None), default=1.0) or 1.0
    slot = (width - left - right) / max(len(rows), 1)
    bars = []
    for index, row in enumerate(rows):
        value = row[metric + "_mean"]
        if value is None:
            continue
        error = row[metric + "_std"] or 0.0
        bar_height = value / maximum * plot_height
        x = left + index * slot + slot * 0.2
        y = top + plot_height - bar_height
        label = Path(row["config"]).stem
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{slot*.6:.1f}" height="{bar_height:.1f}" fill="#3978b8"/>')
        bars.append(f'<text x="{x+slot*.3:.1f}" y="{height-bottom+25}" text-anchor="middle" font-size="13">{escape(label)}</text>')
        bars.append(f'<text x="{x+slot*.3:.1f}" y="{max(top+15,y-8):.1f}" text-anchor="middle" font-size="12">{value:.4g} ± {error:.3g}</text>')
    title = f"{display_label or metric} by model · {dataset_label}"
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{width/2}" y="30" text-anchor="middle" font-size="20" font-weight="bold">{escape(title)}</text>',
           f'<line x1="{left}" y1="{top+plot_height}" x2="{width-right}" y2="{top+plot_height}" stroke="#333"/>',
           *bars, '</svg>']
    output_path.write_text("\n".join(svg), encoding="utf-8")


def main():
    source = Path("results/logs/seed_metrics.jsonl")
    rows = [json.loads(line) for line in source.open(encoding="utf-8")]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["config"]].append(row)
    table = []
    for config, runs in grouped.items():
        record = {"config": config, "dataset": runs[0].get("dataset"),
                  "data_provenance": runs[0].get("data_provenance", "unknown")}
        if len(runs) != 3 or len({run["seed"] for run in runs}) != 3:
            raise SystemExit(f"Expected exactly three distinct seeds for {config}, found {len(runs)}")
        for metric in ("hr@10", "ndcg@10", "training_seconds", "latency_ms", "memory_peak_rss_mb"):
            values = [run[metric] for run in runs if run.get(metric) is not None]
            if not values:
                record[metric + "_mean"] = None
                record[metric + "_std"] = None
                continue
            record[metric + "_mean"] = mean(values)
            record[metric + "_std"] = stdev(values) if len(values) > 1 else 0.0
        table.append(record)
    output = Path("results/tables/summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(table, indent=2), encoding="utf-8")
    plot_dir = Path("results/plots")
    plot_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        for metric in ("hr@10", "ndcg@10", "training_seconds", "latency_ms", "memory_peak_rss_mb"):
            write_svg_chart(table, metric, plot_dir / f"{metric.replace('@', '_')}.svg",
                            str(table[0].get("dataset", "unknown")))
        print("Matplotlib is unavailable; JSON summary and SVG plots were written.")
        return
    for metric in ("hr@10", "ndcg@10", "training_seconds", "latency_ms", "memory_peak_rss_mb"):
        plotted = [row for row in table if row[metric + "_mean"] is not None]
        names = [Path(row["config"]).stem for row in plotted]
        plt.figure(figsize=(10, 5))
        plt.bar(names, [r[metric + "_mean"] for r in plotted], yerr=[r[metric + "_std"] for r in plotted])
        plt.ylabel(metric)
        plt.title(f"{metric} · {table[0].get('dataset', 'unknown')}")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(plot_dir / f"{metric.replace('@', '_')}.png", dpi=180)
        plt.close()
    print(f"Wrote aggregate metrics to {output}")


if __name__ == "__main__":
    main()
