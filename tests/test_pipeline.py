"""Small deterministic tests; no external datasets are needed."""
import unittest
import tempfile
from pathlib import Path
import yaml
from src.data.sessionization import sessionize_events
from src.data.splitting import chronological_split
from src.data.splitting import chronological_three_way_split
from src.evaluation.metrics import hit_rate_at_k, ndcg_at_k
from src.evaluation.latency import benchmark
from src.recommenders.base import apply_session_input
from src.recommenders.item_knn import ItemKNN
from src.recommenders.most_popular import MostPopular
from src.recommenders.session_knn import SessionKNN
from src.recommenders.id_mapping import ItemIdMappedRecommender
from src.utils.config import build_recommender, load_config
from src.utils.item_ids import ItemIdEncoder


class PipelineTests(unittest.TestCase):
    def test_latency_benchmark_reports_percentiles(self):
        result = benchmark(lambda: None, warmups=0, repeats=5)
        self.assertEqual(result["samples"], 5)
        self.assertGreaterEqual(result["p95_ms"], result["p50_ms"])

    def test_session_gap_boundary(self):
        rows = sessionize_events([
            {"visitor_id": "u", "item_id": 1, "timestamp": 1_700_000_000_000},
            {"visitor_id": "u", "item_id": 2, "timestamp": 1_700_001_800_000},
            {"visitor_id": "u", "item_id": 3, "timestamp": 1_700_003_600_001},
        ])
        self.assertEqual([r["session_id"] for r in rows], ["u_0", "u_0", "u_1"])

    def test_chronological_split(self):
        rows = [
            {"session_id": "a", "item_id": 1, "timestamp": 1},
            {"session_id": "a", "item_id": 2, "timestamp": 2},
            {"session_id": "b", "item_id": 3, "timestamp": 3},
            {"session_id": "b", "item_id": 4, "timestamp": 4},
        ]
        train, test = chronological_split(rows, 0.5)
        self.assertEqual(train, {"a": [1, 2]})
        self.assertEqual(test, [("b", [], 3), ("b", [3], 4)])

    def test_global_time_cut_prevents_late_training_session_leakage(self):
        rows = [
            {"session_id": "long", "item_id": 10, "timestamp": 1},
            {"session_id": "other", "item_id": 20, "timestamp": 2},
            {"session_id": "other", "item_id": 21, "timestamp": 3},
            {"session_id": "long", "item_id": 11, "timestamp": 4},
        ]
        train, test = chronological_split(rows, 0.5)
        self.assertEqual(train, {"long": [10], "other": [20]})
        self.assertEqual(test, [("long", [10], 11), ("other", [20], 21)])
        train_items = {item for sequence in train.values() for item in sequence}
        self.assertLess(max(int(row["timestamp"]) for row in rows if row["item_id"] in train_items), 3)

    def test_chronological_train_validation_test_partitions(self):
        rows = [{"session_id": "history", "item_id": index, "timestamp": index}
                for index in range(20)]
        train, validation, test = chronological_three_way_split(rows, 0.6, 0.2)
        self.assertEqual(train["history"], list(range(12)))
        self.assertEqual(validation[0], ("history", list(range(12)), 12))
        self.assertEqual(test[0], ("history", list(range(16)), 16))

    def test_id_round_trip(self):
        encoder = ItemIdEncoder().fit([30, 10, 20])
        self.assertEqual(encoder.decode_sequence(encoder.encode_sequence([20, 30])), [20, 30])

    def test_metrics(self):
        self.assertEqual(hit_rate_at_k([4, 2, 1], 2, 10), 1)
        self.assertAlmostEqual(ndcg_at_k([4, 2, 1], 2, 10), 1 / 1.584962500721156)
        self.assertEqual(ndcg_at_k([4, 2, 1], 8, 10), 0)

    def test_input_policy_and_exclusion(self):
        self.assertEqual(apply_session_input([1, 2, 3, 4, 5, 6], "last_5"), [2, 3, 4, 5, 6])
        model = MostPopular().fit({"a": [1, 2, 3], "b": [1, 3, 4]})
        self.assertNotIn(1, model.recommend([1]))

    def test_id_adapter_decodes_ids_and_excludes_all_prior_clicks(self):
        config = load_config("configs/most_popular.yaml")
        config["session_input"]["type"] = "last_item"
        model = build_recommender(config).fit({"a": [100, 200, 300], "b": [100, 200, 400]})
        prediction = model.recommend([100, 200], 10)
        self.assertTrue(set(prediction).issubset({100, 200, 300, 400}))
        self.assertTrue(set(prediction).isdisjoint({100, 200}))

    def test_item_knn_excludes_clicked_items(self):
        model = ItemKNN().fit({"a": [1, 2, 3], "b": [1, 2, 4]})
        self.assertNotIn(2, model.recommend([1, 2]))

    def test_item_knn_cosine_prefers_more_consistent_cooccurrence(self):
        model = ItemKNN().fit({"a": [1, 2], "b": [1, 2], "c": [1, 3]})
        self.assertGreater(dict(model.neighbors[1])[2], dict(model.neighbors[1])[3])
        self.assertEqual(model.recommend([1])[0], 2)

    def test_session_knn_votes_for_next_item_of_similar_prefix(self):
        model = SessionKNN().fit({"a": [1, 2, 3], "b": [4, 5, 6]})
        self.assertEqual(model.recommend([1])[0], 2)

    def test_config_switches_recommender(self):
        expected = {"most_popular": MostPopular, "item_knn": ItemKNN, "session_knn": SessionKNN}
        for name in ("most_popular", "item_knn", "session_knn", "gru", "lstm", "transformer"):
            config = load_config(f"configs/{name}.yaml")
            model = build_recommender(config)
            self.assertIsInstance(model, ItemIdMappedRecommender)
            if name in expected:
                self.assertIsInstance(model.inner, expected[name])
            elif name in {"gru", "lstm", "transformer"}:
                self.assertEqual(model.kind, name)
        neural_config = load_config("configs/gru.yaml")
        neural_config["embeddings"]["dimension"] = 12
        self.assertEqual(build_recommender(neural_config).inner.embedding_dim, 12)

    def test_four_pipeline_components_are_selectable_in_yaml(self):
        config = load_config("configs/gru.yaml")
        config["session_input"]["type"] = "last_5"
        config["scoring"]["type"] = "hnsw"
        config["embeddings"]["type"] = "tied_input_output"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "swap.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            loaded = load_config(path)
        self.assertEqual(loaded["recommender"]["type"], "gru")
        self.assertEqual(loaded["session_input"]["type"], "last_5")
        self.assertEqual(loaded["scoring"]["type"], "hnsw")
        self.assertEqual(loaded["embeddings"]["type"], "tied_input_output")

    def test_exact_scoring_order(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional in minimal CPU test environment")
        from src.scoring.brute_force import BruteForceScorer
        ids, scores = BruteForceScorer().fit(np.array([[1, 0], [0, 1], [1, 1]], dtype="float32")).search(
            np.array([[0.9, 0.2]], dtype="float32"), 2)
        self.assertEqual(ids.tolist(), [[2, 0]])
        self.assertEqual(scores.shape, (1, 2))

    def test_hnsw_exact_agreement_on_tiny_catalog(self):
        try:
            import numpy as np
            import hnswlib  # noqa: F401
        except ImportError:
            self.skipTest("NumPy and hnswlib are optional")
        from src.scoring.brute_force import BruteForceScorer
        from src.scoring.hnsw import HNSWScorer
        vectors = np.array([[1., 0.], [0., 1.], [0.8, 0.8]], dtype="float32")
        queries = np.array([[1., 0.], [0., 1.]], dtype="float32")
        exact, _ = BruteForceScorer().fit(vectors).search(queries, 1)
        approx, _ = HNSWScorer().fit(vectors).search(queries, 1)
        self.assertTrue((exact == approx).all())


if __name__ == "__main__":
    unittest.main()
