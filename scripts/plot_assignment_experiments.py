"""Create labeled SVG plots from run_assignment_experiments.py output."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.generate_results import write_svg_chart


def as_chart_rows(summaries, mean_key, std_key):
    model_labels = {"most_popular": "Popular", "item_knn": "Item-kNN", "session_knn": "Session-kNN",
                    "gru": "GRU", "lstm": "LSTM", "transformer": "Transformer"}
    protocol_labels = {"strict_time": "Strict", "leave_last_out": "LLO"}
    return [{"config": f"{model_labels.get(row['model'], row['model'])} · {protocol_labels.get(row['protocol'], row['protocol'])}",
             "value_mean": row.get(mean_key), "value_std": row.get(std_key, 0.0)} for row in summaries]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/tables/assignment_experiments.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/plots/assignment"))
    args = parser.parse_args()
    report = json.loads(args.input.read_text(encoding="utf-8"))
    summaries, runs = report["summary"], report["runs"]
    if not summaries:
        raise SystemExit("No assignment experiment summaries found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = summaries[0]["dataset"]
    for metric, output in (("hr@10", "experiment1_hr10.svg"),
                           ("ndcg@10", "experiment1_ndcg10.svg")):
        write_svg_chart(as_chart_rows(summaries, metric + "_mean", metric + "_std"),
                        "value", args.output_dir / output, dataset, metric)
    label = lambda row: f"{ {'most_popular':'Popular','item_knn':'Item-kNN','session_knn':'Session-kNN'}.get(row['model'], row['model']) } · { {'strict_time':'Strict','leave_last_out':'LLO'}.get(row['protocol'], row['protocol']) }"
    shuffle_rows = [{"config": label(row),
                     "value_mean": row["shuffle_overlap_mean"], "value_std": row["shuffle_overlap_std"]}
                    for row in summaries]
    write_svg_chart(shuffle_rows, "value", args.output_dir / "experiment3_shuffle_overlap.svg", dataset,
                    "Mean top-10 overlap after shuffle")
    length_rows = []
    for row in summaries:
        for bucket, metrics in row["length_buckets"].items():
            length_rows.append({"config": f"{label(row)} · {bucket}",
                                "value_mean": metrics["hr@10"]["mean"],
                                "value_std": metrics["hr@10"]["std"]})
    write_svg_chart(length_rows, "value", args.output_dir / "experiment2_session_length.svg", dataset,
                    "HR@10 by original full session length")
    cold_rows = [{"config": label(row),
                  "value_mean": row["cold_start_recommendable_count"], "value_std": 0.0}
                 for row in summaries]
    write_svg_chart(cold_rows, "value", args.output_dir / "experiment6_cold_start.svg", dataset,
                    "Cold-start recommendations across three seeds")
    neighbor_rows = [{"model": row["model"], "protocol": row["protocol"], "seed": row["seed"],
                      "neighbors": row["gru_output_neighbors"]}
                     for row in runs if row["gru_output_neighbors"]]
    if neighbor_rows:
        (args.output_dir.parent / "gru_nearest_neighbors.json").write_text(
            json.dumps(neighbor_rows, indent=2), encoding="utf-8")
    print(f"Wrote assignment SVG plots to {args.output_dir}")


if __name__ == "__main__":
    main()
