"""Plot recorded exact/HNSW catalog benchmark JSON without inventing points."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


def write_svg(path: Path, title: str, x_label: str, y_label: str, series: list[tuple[str, list[tuple[float, float]]]]):
    width, height, left, right, top, bottom = 900, 560, 100, 50, 65, 90
    points = [point for _, rows in series for point in rows]
    if not points:
        raise ValueError("Cannot plot a benchmark with no measured points")
    xmin, xmax = min(x for x, _ in points), max(x for x, _ in points)
    ymin, ymax = min(y for _, y in points), max(y for _, y in points)
    if xmin == xmax: xmax = xmin + 1
    if ymin == ymax: ymax = ymin + 1
    def xy(x, y):
        return (left + (x-xmin)/(xmax-xmin)*(width-left-right),
                height-bottom-(y-ymin)/(ymax-ymin)*(height-top-bottom))
    colors = ("#2b6cb0", "#c05621", "#2f855a", "#805ad5", "#b83280", "#718096")
    content = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
               '<rect width="100%" height="100%" fill="white"/>',
               f'<text x="{width/2}" y="30" text-anchor="middle" font-size="20" font-weight="bold">{escape(title)}</text>',
               f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
               f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
               f'<text x="{width/2}" y="{height-25}" text-anchor="middle" font-size="14">{escape(x_label)}</text>',
               f'<text x="22" y="{height/2}" transform="rotate(-90 22 {height/2})" text-anchor="middle" font-size="14">{escape(y_label)}</text>']
    legend_y = top
    for index, (name, rows) in enumerate(series):
        color = colors[index % len(colors)]
        mapped = [xy(x, y) for x, y in rows]
        if mapped:
            content.append('<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
                color, " ".join(f"{x:.1f},{y:.1f}" for x,y in mapped)))
            content.extend(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>' for x,y in mapped)
        content += [f'<line x1="{width-190}" y1="{legend_y}" x2="{width-170}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>',
                    f'<text x="{width-162}" y="{legend_y+4}" font-size="12">{escape(name)}</text>']
        legend_y += 20
    content.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(content), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/tables/scoring_scale_synthetic.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()
    records = json.loads(args.input.read_text(encoding="utf-8"))
    recall_series = []
    for row in records:
        recall_series.append((f"N={row['catalog_size']} · ef={row['hnsw_tradeoffs'][0]['ef_search']}",
                              [(float(trade["single_query_latency"]["mean_ms"]), float(trade["recall_at_k"]))
                               for trade in row["hnsw_tradeoffs"]]))
    write_svg(args.output_dir / "hnsw_recall_vs_latency.svg",
              "HNSW recall vs. measured single-query latency · synthetic benchmark",
              "HNSW search latency (ms)", "Recall@k vs. exact dot product", recall_series)
    write_svg(args.output_dir / "catalog_size_latency.svg",
              "Exact and HNSW search latency by catalog size · synthetic benchmark",
              "Catalog items", "Single-query latency (ms)",
              [("Exact", [(row["catalog_size"], row["exact_single_query_latency"]["mean_ms"]) for row in records]),
               ("HNSW · best ef setting", [(row["catalog_size"], min(x["single_query_latency"]["mean_ms"]
                   for x in row["hnsw_tradeoffs"])) for row in records])])
    print(f"Wrote benchmark plots for {len(records)} measured catalog sizes")


if __name__ == "__main__":
    main()
