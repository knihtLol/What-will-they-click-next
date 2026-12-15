"""PyTorch GRU, LSTM and causal Transformer next-item recommenders."""
from __future__ import annotations

from collections.abc import Sequence
import time
from .base import Recommender, apply_session_input
from src.training.examples import TrainingExampleIndex


class NeuralSequenceRecommender(Recommender):
    """Sequence encoder with selectable item vectors and catalog scorer.

    The item IDs passed to fit/predict are dense internal IDs. The application
    adapter in ``src.recommenders.id_mapping`` translates external product IDs.
    """

    def __init__(self, kind: str, embedding_dim: int = 64, hidden_dim: int = 128,
                 num_layers: int = 1, num_heads: int = 4, dropout: float = 0.1,
                 max_sequence_length: int = 512, top_k: int = 10):
        super().__init__(top_k)
        if kind not in {"gru", "lstm", "transformer"}:
            raise ValueError(f"Unknown neural model: {kind}")
        if embedding_dim <= 0 or hidden_dim <= 0 or num_layers <= 0:
            raise ValueError("embedding_dim, hidden_dim and num_layers must be positive")
        self.kind, self.embedding_dim, self.hidden_dim = kind, embedding_dim, hidden_dim
        self.num_layers, self.num_heads, self.dropout = num_layers, num_heads, dropout
        self.max_sequence_length = max_sequence_length

    def fit(self, sessions: dict[str, list[int]], epochs: int = 10, batch_size: int = 256,
            learning_rate: float = 0.001, device: str = "cpu", seed: int = 42,
            session_input: str = "whole_session", scoring_strategy: str = "full_softmax",
            embedding_strategy: str = "output_embeddings", scoring_params: dict | None = None,
            max_gpu_hours: float = 2.0, embedding_params: dict | None = None):
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise RuntimeError("Neural recommenders require PyTorch; install requirements.txt") from exc
        import random
        if scoring_strategy not in {"full_softmax", "brute_force", "hnsw"}:
            raise ValueError(f"Unknown scoring strategy: {scoring_strategy}")
        if embedding_strategy not in {"output_embeddings", "cooccurrence", "tied_input_output"}:
            raise ValueError(f"Unknown embedding strategy: {embedding_strategy}")
        if epochs < 1 or batch_size < 1 or learning_rate <= 0:
            raise ValueError("epochs/batch_size must be positive and learning_rate must be positive")
        if max_gpu_hours <= 0:
            raise ValueError("max_gpu_hours must be positive")
        if self.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive")
        torch.manual_seed(seed)
        random.seed(seed)
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   "cpu" if device == "auto" else device)
        self.num_items = max((item for sequence in sessions.values() for item in sequence), default=-1) + 1
        if self.num_items < 1:
            raise ValueError("Cannot train a neural recommender without training items")
        cooccurrence_vectors = None
        if embedding_strategy == "cooccurrence":
            cooccurrence_vectors = _build_cooccurrence_vectors(
                sessions, self.num_items, self.embedding_dim, seed,
                engine=(embedding_params or {}).get("engine", "local")
            )
        self._build_model(nn, embedding_strategy, cooccurrence_vectors)
        self.model.to(self.device)
        examples = TrainingExampleIndex(sessions)
        if not len(examples):
            raise ValueError("At least one session with two items is required")
        self.training_examples_per_epoch = len(examples)
        self.training_examples_total = len(examples) * epochs
        self.training_examples_seen = 0
        self.training_batches = 0
        self.completed_epochs = 0
        self.training_index_bytes = examples.index_bytes
        self.training_device = str(self.device)
        self.gpu_used = self.device.type == "cuda"
        self.peak_gpu_memory_allocated_mb = None
        self.peak_gpu_memory_reserved_mb = None
        if self.gpu_used:
            torch.cuda.reset_peak_memory_stats(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        deadline = time.monotonic() + max_gpu_hours * 3600
        self.budget_exhausted = False
        for epoch in range(epochs):
            order = examples.shuffled_order(seed, epoch)
            self.model.train()
            epoch_completed = True
            for start in range(0, len(examples), batch_size):
                if time.monotonic() >= deadline:
                    self.budget_exhausted = True
                    epoch_completed = False
                    break
                batch_indices = order[start:start + batch_size]
                batch = [examples.get(index, session_input, self.max_sequence_length)
                         for index in batch_indices]
                lengths = torch.tensor([len(prefix) for prefix, _ in batch], device=self.device)
                width = int(lengths.max())
                inputs = torch.zeros((len(batch), width), dtype=torch.long, device=self.device)
                for row, (prefix, _) in enumerate(batch):
                    inputs[row, :len(prefix)] = torch.tensor(prefix, device=self.device)
                targets = torch.tensor([target for _, target in batch], device=self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(inputs, lengths)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                self.training_batches += 1
                self.training_examples_seen += len(batch)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                if time.monotonic() >= deadline and start + len(batch_indices) < len(examples):
                    self.budget_exhausted = True
                    epoch_completed = False
                    break
            if epoch_completed:
                self.completed_epochs = epoch + 1
            if self.budget_exhausted:
                break
        self.model.eval()
        self.scoring_strategy = scoring_strategy
        self.embedding_strategy = embedding_strategy
        self.session_input = session_input
        self._initialize_retriever(scoring_params or {}, seed)
        if self.gpu_used:
            self.peak_gpu_memory_allocated_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            self.peak_gpu_memory_reserved_mb = torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)
        return self

    def _build_model(self, nn, embedding_strategy, cooccurrence_vectors):
        owner = self
        class SequenceModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.item_embedding = nn.Embedding(owner.num_items, owner.embedding_dim)
                if owner.kind in {"gru", "lstm"}:
                    layer = nn.GRU if owner.kind == "gru" else nn.LSTM
                    self.sequence = layer(owner.embedding_dim, owner.hidden_dim, owner.num_layers,
                                          batch_first=True, dropout=owner.dropout if owner.num_layers > 1 else 0)
                    state_dim = owner.hidden_dim
                else:
                    if owner.num_heads <= 0:
                        raise ValueError("num_heads must be positive")
                    if owner.embedding_dim % owner.num_heads:
                        raise ValueError("embedding_dim must be divisible by num_heads for Transformer")
                    layer = nn.TransformerEncoderLayer(owner.embedding_dim, owner.num_heads,
                                                       dim_feedforward=owner.hidden_dim, dropout=owner.dropout,
                                                       batch_first=True, norm_first=True)
                    self.sequence = nn.TransformerEncoder(layer, owner.num_layers)
                    # Learned positions make order observable to self-attention.
                    self.position_embedding = nn.Embedding(owner.max_sequence_length, owner.embedding_dim)
                    state_dim = owner.embedding_dim
                self.state_projection = nn.Identity() if state_dim == owner.embedding_dim else \
                    nn.Linear(state_dim, owner.embedding_dim, bias=False)
                if embedding_strategy == "output_embeddings":
                    self.item_vectors = nn.Parameter(torch.empty(owner.num_items, owner.embedding_dim))
                    nn.init.normal_(self.item_vectors, mean=0.0, std=owner.embedding_dim ** -0.5)
                    self.output_bias = nn.Parameter(torch.zeros(owner.num_items))
                elif embedding_strategy == "tied_input_output":
                    self.item_vectors = self.item_embedding.weight
                    self.register_parameter("output_bias", None)
                else:
                    self.register_buffer("item_vectors", torch.as_tensor(cooccurrence_vectors, dtype=torch.float32))
                    self.register_parameter("output_bias", None)
                self.dropout = nn.Dropout(owner.dropout)

            def encode(self, inputs, lengths):
                encoded = self.dropout(self.item_embedding(inputs))
                if owner.kind == "transformer":
                    positions = torch.arange(inputs.shape[1], device=inputs.device).unsqueeze(0)
                    encoded = encoded + self.position_embedding(positions)
                    width = inputs.shape[1]
                    causal_mask = nn.Transformer.generate_square_subsequent_mask(width, device=inputs.device)
                    padding_mask = positions.expand(inputs.shape[0], -1) >= lengths.unsqueeze(1)
                    encoded = self.sequence(encoded, mask=causal_mask, src_key_padding_mask=padding_mask)
                else:
                    encoded, _ = self.sequence(encoded)
                rows = torch.arange(inputs.shape[0], device=inputs.device)
                state = encoded[rows, lengths - 1]
                return self.state_projection(state)

            def forward(self, inputs, lengths):
                query = self.encode(inputs, lengths)
                logits = query @ self.item_vectors.T
                if self.output_bias is not None:
                    logits = logits + self.output_bias
                return logits
        import torch
        self.model = SequenceModel()

    def _initialize_retriever(self, params: dict, seed: int):
        from src.utils.config import build_scorer
        self.retriever = build_scorer({"scoring": {"type": self.scoring_strategy, "params": params}, "seed": seed})
        import numpy as np
        vectors = self.model.item_vectors.detach().cpu().numpy().astype(np.float32)
        bias = self.model.output_bias
        if bias is not None and self.scoring_strategy in {"brute_force", "hnsw"}:
            vectors = np.concatenate([vectors, bias.detach().cpu().numpy()[:, None]], axis=1)
        self._retriever_vectors = vectors
        if self.scoring_strategy in {"brute_force", "hnsw"}:
            self.retriever.fit(vectors)

    def predict(self, session: Sequence[int], k: int | None = None) -> list[int]:
        if not hasattr(self, "model"):
            raise RuntimeError("Call fit before predict")
        import numpy as np
        import torch
        requested = self.top_k if k is None else k
        if requested < 1:
            raise ValueError("k must be positive")
        filtered = apply_session_input(session, getattr(self, "session_input", "whole_session"))
        filtered = [int(item) for item in filtered if 0 <= int(item) < self.num_items]
        if not filtered:
            return []
        filtered = filtered[-self.max_sequence_length:]
        seen = set(filtered)
        available = self.num_items - len(seen)
        if available <= 0:
            return []
        count = min(requested, available)
        self.model.eval()
        with torch.no_grad():
            inputs = torch.tensor([filtered], dtype=torch.long, device=self.device)
            lengths = torch.tensor([len(filtered)], device=self.device)
            query = self.model.encode(inputs, lengths)
            if self.scoring_strategy == "full_softmax":
                logits = self.model(inputs, lengths)
                if seen:
                    logits[:, list(seen)] = -torch.inf
                indices, values = self.retriever.search(logits, count)
                del values
                return indices[0].cpu().tolist()
            query_vector = query.cpu().numpy().astype(np.float32)
            if self.model.output_bias is not None:
                query_vector = np.concatenate([query_vector, np.ones((1, 1), dtype=np.float32)], axis=1)
            search_count = min(self.num_items, count + len(seen)) if self.scoring_strategy == "hnsw" else self.num_items
            identifiers, _ = self.retriever.search(query_vector, search_count)
            candidates = [int(item) for item in identifiers[0] if int(item) not in seen]
            if len(candidates) < count and self.scoring_strategy == "hnsw":
                search_count = min(self.num_items, max(search_count * 2, count + len(seen)))
                identifiers, _ = self.retriever.search(query_vector, search_count)
                candidates = [int(item) for item in identifiers[0] if int(item) not in seen]
            return candidates[:count]


def _build_cooccurrence_vectors(sessions, num_items: int, dimension: int, seed: int, engine="local"):
    """Training-only PPMI vectors using sparse randomized SVD."""
    try:
        import numpy as np
        from scipy.sparse import coo_matrix
        from sklearn.decomposition import TruncatedSVD
    except ImportError as exc:
        raise RuntimeError("Co-occurrence vectors require NumPy, SciPy and scikit-learn") from exc
    from collections import Counter
    from itertools import combinations
    pair_counts = Counter()
    item_counts = Counter()
    if engine == "pyspark":
        from src.embeddings.cooccurrence import spark_cooccurrence
        rows = [(sid, int(item)) for sid, sequence in sessions.items() for item in set(sequence)]
        pair_frame = spark_cooccurrence(rows)
        try:
            for row in pair_frame.collect():
                pair_counts[int(row["source"]), int(row["target"])] = int(row["count"])
        finally:
            pair_frame.sparkSession.stop()
    elif engine == "local":
        for sequence in sessions.values():
            unique = sorted(set(sequence))
            item_counts.update(unique)
            for left, right in combinations(unique, 2):
                pair_counts[left, right] += 1
                pair_counts[right, left] += 1
        for item, frequency in item_counts.items():
            pair_counts[item, item] = frequency
    else:
        raise ValueError("cooccurrence engine must be local or pyspark")
    if not pair_counts:
        raise ValueError("Cannot build co-occurrence vectors without item co-occurrences")
    rows, columns, values = [], [], []
    row_totals = Counter()
    for (left, right), count in pair_counts.items():
        row_totals[left] += count
    total = float(sum(pair_counts.values()))
    for (left, right), count in pair_counts.items():
        pmi = np.log((count * total) / (row_totals[left] * row_totals[right]))
        if pmi > 0:
            rows.append(left)
            columns.append(right)
            values.append(float(pmi))
    matrix = coo_matrix((values, (rows, columns)), shape=(num_items, num_items), dtype=np.float32).tocsr()
    if num_items < 2 or matrix.nnz == 0:
        raise ValueError("Co-occurrence matrix has insufficient rank for vector generation")
    components = min(dimension, num_items - 1)
    vectors = TruncatedSVD(n_components=components, random_state=seed).fit_transform(matrix)
    if components < dimension:
        vectors = np.pad(vectors, ((0, 0), (0, dimension - components)))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)
