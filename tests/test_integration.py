"""End-to-end synthetic pipeline tests; results are written only to temp dirs."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.preprocessing import load_retailrocket
from src.data.preprocessing import load_movielens_1m
from src.data.item_metadata import load_retailrocket_categories
from src.data.sessionization import sessionize_events
from src.data.splitting import chronological_split, chronological_user_history_split
from src.evaluation.evaluator import evaluate
from src.evaluation.experiments import evaluate_by_session_length, compare_shuffled_recommendations, nearest_neighbors_for_items
from src.evaluation.attention import extract_transformer_attention
from src.recommenders.base import apply_session_input
from src.training.trainer import train
from src.utils.config import build_recommender, load_config
from scripts.dataset_statistics import summarize
from scripts.run_assignment_experiments import validate_dataset_interactions
from scripts.validate_retailrocket_events import validate_events


class SyntheticIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp.name)
        self.csv_path = self.temp_path / "events.csv"
        with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["timestamp", "visitorid", "event", "itemid"])
            writer.writeheader()
            for visitor in range(20):
                base = 1_700_000_000_000 + visitor * 3_600_000
                items = [100 + visitor % 8, 200 + visitor % 8, 300 + visitor % 8, 400 + visitor % 8]
                for index, item in enumerate(items):
                    writer.writerow({"timestamp": base + index * 60_000, "visitorid": visitor,
                                     "event": "view", "itemid": item})

    def tearDown(self):
        self.temp.cleanup()

    def prepared_records(self):
        events = load_retailrocket(self.csv_path)
        sessions = sessionize_events(events)
        grouped = {}
        for row in sessions:
            grouped.setdefault(row["session_id"], []).append(row)
        records = [{"session_id": sid, "data_kind": "synthetic",
                    "items": [row["item_id"] for row in sorted(rows, key=lambda x: x["timestamp"])],
                    "timestamps": [row["timestamp"] for row in sorted(rows, key=lambda x: x["timestamp"])]}
                   for sid, rows in grouped.items()]
        return records

    def test_raw_to_results_for_each_baseline(self):
        records = self.prepared_records()
        rows = [{"session_id": record["session_id"], "item_id": item, "timestamp": timestamp}
                for record in records for item, timestamp in zip(record["items"], record["timestamps"])]
        train_sequences, test_queries = chronological_split(rows, 0.8)
        self.assertEqual(len(train_sequences), 16)
        configs = ["most_popular", "item_knn", "session_knn"]
        for name in configs:
            with self.subTest(recommender=name):
                config = load_config(ROOT / "configs" / f"{name}.yaml")
                model = build_recommender(config)
                model, elapsed = train(model, train_sequences, config)
                measured = evaluate(model, test_queries, 10)
                self.assertEqual(measured["queries"], len(test_queries))
                self.assertGreaterEqual(measured["hr@10"], 0.0)
                self.assertGreaterEqual(measured["ndcg@10"], 0.0)
                self.assertGreaterEqual(elapsed, 0.0)
                prediction = model.recommend(test_queries[0][1], 10)
                self.assertLessEqual(len(prediction), 10)
                self.assertTrue(set(prediction).isdisjoint(test_queries[0][1]))
                self.assertTrue(set(prediction).issubset({item for seq in train_sequences.values() for item in seq}))
                output_path = self.temp_path / f"{name}.json"
                output_path.write_text(json.dumps({**measured, "training_seconds": elapsed}), encoding="utf-8")
                self.assertTrue(json.loads(output_path.read_text(encoding="utf-8"))["hr@10"] >= 0.0)

    def test_yaml_training_cli_round_trip_and_external_ids(self):
        data_path = self.temp_path / "sessions.jsonl"
        subprocess.run([sys.executable, str(ROOT / "scripts/prepare_data.py"), "--dataset", "retailrocket",
                        "--input", str(self.csv_path), "--output", str(data_path), "--provenance", "synthetic"],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        self.assertTrue(data_path.exists())
        prepared = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len({row["visitor_id"] for row in prepared}), 20)
        self.assertEqual(summarize(prepared)["unique_visitor_count"], 20)
        config = load_config(ROOT / "configs/most_popular.yaml")
        config_path = self.temp_path / "config.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        output_path = self.temp_path / "result.json"
        subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), "--config", str(config_path),
                        "--data", str(data_path), "--output", str(output_path)],
                       cwd=ROOT, check=True, capture_output=True, text=True)
        result = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(result["dataset"], "synthetic_click_fixture")
        self.assertEqual(result["interaction_type"], "synthetic_click")
        self.assertIn("memory_peak_rss_mb", result)
        self.assertEqual(result["training_status"], "completed")
        self.assertTrue(result["training_complete"])
        self.assertFalse(result["gpu_used"])
        self.assertIn("peak_process_rss_mb", result)

    def test_movielens_keeps_ratings_distinct_and_time_splits(self):
        path = self.temp_path / "ratings.dat"
        path.write_text("u1::1::5::1\nu1::2::4::3\nu1::3::3::5\nu1::1::4::7\n"
                        "u2::1::4::2\nu2::2::5::4\nu2::3::3::6\nu2::1::5::8\n",
                        encoding="latin-1")
        events = load_movielens_1m(path)
        self.assertEqual(len(events), 8)
        self.assertTrue(all(event["event_type"] == "rating" for event in events))
        records = []
        for user in {event["visitor_id"] for event in events}:
            user_events = sorted((event for event in events if event["visitor_id"] == user),
                                 key=lambda event: event["timestamp"])
            records.append({"session_id": f"movielens_user_{user}", "interaction_type": "rating",
                            "items": [event["item_id"] for event in user_events],
                            "timestamps": [event["timestamp"] for event in user_events],
                            "ratings": [event["rating"] for event in user_events]})
        train_histories, test = chronological_user_history_split(records, 0.5)
        self.assertTrue(train_histories)
        self.assertTrue(test)
        self.assertTrue(all(len(record["ratings"]) == len(record["items"]) for record in records))
        self.assertTrue(all(event["event_type"] == "rating" for event in events))
        config = load_config(ROOT / "configs/movielens_gru.yaml")
        config["recommender"] = {"type": "most_popular", "params": {}}
        model = build_recommender(config)
        model, elapsed = train(model, train_histories, config)
        known = {item for sequence in train_histories.values() for item in sequence}
        evaluable = [query for query in test if query[2] in known]
        result = evaluate(model, evaluable, 10)
        result_path = self.temp_path / "movielens_metrics.json"
        result_path.write_text(json.dumps({**result, "training_seconds": elapsed,
                                          "interaction_type": "rating"}), encoding="utf-8")
        self.assertEqual(json.loads(result_path.read_text(encoding="utf-8"))["interaction_type"], "rating")

    def test_retailrocket_category_metadata_cutoff_and_tree(self):
        properties = self.temp_path / "properties.csv"
        properties.write_text("timestamp,itemid,property,value\n"
                              "10,1,categoryid,3\n20,1,categoryid,4\n"
                              "10,2,categoryid,3\n30,3,categoryid,99\n", encoding="utf-8")
        tree = self.temp_path / "category_tree.csv"
        tree.write_text("categoryid,parentid\n1,\n2,1\n3,2\n4,1\n", encoding="utf-8")
        categories = load_retailrocket_categories([properties], tree, cutoff_timestamp=15)
        self.assertEqual(categories, {1: 1, 2: 1})

    def test_streaming_retailrocket_raw_validator(self):
        result = validate_events(self.csv_path)
        self.assertEqual(result["row_count"], 80)
        self.assertEqual(result["event_type_counts"], {"view": 80})
        self.assertEqual(result["unique_visitor_count_valid_rows"], 20)
        self.assertEqual(result["unique_item_count_valid_rows"], 32)
        self.assertEqual(result["invalid_id_or_timestamp_rows"], 0)

    def test_experiment_runner_rejects_rating_click_dataset_mismatch(self):
        ratings = [{"session_id": "u1", "interaction_type": "rating"}]
        clicks = [{"session_id": "s1", "interaction_type": "click"}]
        with self.assertRaisesRegex(ValueError, "cannot consume MovieLens"):
            validate_dataset_interactions("retailrocket", ratings, synthetic=False)
        with self.assertRaisesRegex(ValueError, "requires MovieLens"):
            validate_dataset_interactions("movielens-1m", clicks, synthetic=False)
        validate_dataset_interactions("retailrocket", clicks, synthetic=False)
        validate_dataset_interactions("retailrocket", ratings, synthetic=True)

    def test_session_buckets_use_original_session_lengths(self):
        class Model:
            def recommend(self, session, k):
                return [10, 11]
        queries = [("short-prefix", [1], 10), ("long-prefix", [1, 2], 11)]
        result = evaluate_by_session_length(Model(), queries, session_lengths={"short-prefix": 8,
                                                                               "long-prefix": 12})
        self.assertEqual(set(result), {"6-10", "11+"})

    def test_shuffled_overlap_handles_short_catalog_rankings(self):
        class Model:
            def recommend(self, session, k):
                return [10, 11]
        result = compare_shuffled_recommendations(Model(), [("s", [1], 10)], k=10, seed=1)
        self.assertEqual(result["mean_top_k_overlap"], 1.0)

    def test_multiple_item_neighbor_helper_when_numpy_available(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        vectors = np.array([[1., 0.], [.9, .1], [0., 1.], [.1, .9], [-1., 0.], [0., -1.]], dtype="float32")
        result = nearest_neighbors_for_items(vectors, [10, 11, 12, 13, 14, 15], [10, 12], k=5)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[10]), 5)
        self.assertEqual(result[10][0]["item_id"], 11)

    def test_neural_end_to_end_if_torch_available(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch is not installed")
        records = self.prepared_records()
        rows = [{"session_id": record["session_id"], "item_id": item, "timestamp": timestamp}
                for record in records for item, timestamp in zip(record["items"], record["timestamps"])]
        train_sequences, test_queries = chronological_split(rows, 0.8)
        for name in ("gru", "lstm", "transformer"):
            with self.subTest(model=name):
                config = load_config(ROOT / "configs" / f"{name}.yaml")
                config["recommender"]["params"].update({"embedding_dim": 8, "hidden_dim": 16,
                                                        "num_layers": 1, "num_heads": 2,
                                                        "max_sequence_length": 16})
                config["embeddings"]["dimension"] = 8
                config["training"].update({"epochs": 1, "batch_size": 16})
                config["device"] = "cpu"
                model = build_recommender(config)
                model, _ = train(model, train_sequences, config)
                result = evaluate(model, test_queries, 10)
                self.assertGreater(model.training_examples_per_epoch, 0)
                self.assertEqual(model.training_examples_seen, model.training_examples_total)
                self.assertGreater(model.training_batches, 0)
                self.assertEqual(result["queries"], len(test_queries))
                self.assertTrue(all(len(model.recommend(prefix, 10)) <= 10 for _, prefix, _ in test_queries))
                if name == "transformer":
                    import torch
                    inner = model.inner
                    prefix = test_queries[0][1]
                    encoded = [model.encoder.item_to_index[item] for item in prefix
                               if item in model.encoder.item_to_index]
                    if encoded:
                        values = torch.tensor([encoded], dtype=torch.long, device=inner.device)
                        lengths = torch.tensor([len(encoded)], dtype=torch.long, device=inner.device)
                        attention = extract_transformer_attention(inner.model, values, lengths)
                        self.assertEqual(len(attention), config["recommender"]["params"]["num_layers"])
                        self.assertEqual(attention[0].shape[-2:], (len(encoded), len(encoded)))

    def test_neural_scoring_and_vector_strategies_if_dependencies_available(self):
        try:
            import torch  # noqa: F401
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch and NumPy are required for neural scorer integration")
        records = self.prepared_records()
        rows = [{"session_id": record["session_id"], "item_id": item, "timestamp": timestamp}
                for record in records for item, timestamp in zip(record["items"], record["timestamps"])]
        train_sequences, test_queries = chronological_split(rows, 0.8)
        combinations = [("output_embeddings", "full_softmax"),
                        ("output_embeddings", "brute_force"),
                        ("tied_input_output", "brute_force")]
        try:
            import scipy  # noqa: F401
            import sklearn  # noqa: F401
            combinations.append(("cooccurrence", "brute_force"))
        except ImportError:
            pass
        try:
            import hnswlib  # noqa: F401
            combinations.append(("output_embeddings", "hnsw"))
        except ImportError:
            pass
        for embedding_kind, scoring_kind in combinations:
            with self.subTest(embeddings=embedding_kind, scoring=scoring_kind):
                config = load_config(ROOT / "configs/gru.yaml")
                config["embeddings"].update({"type": embedding_kind, "dimension": 8, "engine": "local"})
                config["scoring"]["type"] = scoring_kind
                config["recommender"]["params"].update({"hidden_dim": 8, "num_layers": 1})
                config["training"].update({"epochs": 1, "batch_size": 16})
                config["device"] = "cpu"
                model = build_recommender(config)
                model, _ = train(model, train_sequences, config)
                result = evaluate(model, test_queries, 10)
                self.assertEqual(result["queries"], len(test_queries))
                self.assertTrue(all(set(model.recommend(prefix, 10)).issubset(
                    {item for sequence in train_sequences.values() for item in sequence})
                    for _, prefix, _ in test_queries))


if __name__ == "__main__":
    unittest.main()
