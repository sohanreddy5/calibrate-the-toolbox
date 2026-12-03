"""Real retrieval routers (BM25, Dense Bi-Encoder, Cross-Encoder) with leakage-free [0, 1] scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_tool_text(text: str) -> List[str]:
    """Split snake_case, camelCase, and punctuation cleanly for BM25."""
    s = _CAMEL_RE.sub(r"\1 \2", text).replace("_", " ").replace("-", " ").replace(".", " ")
    return _TOKEN_RE.findall(s.lower())


@dataclass
class ToolDoc:
    tool_id: int
    name: str
    server: str
    text: str
    token_cost: float


class BM25Router:
    """Okapi BM25 tool retriever with analytic [0, 1] score mapping."""

    def __init__(self, tool_texts: Sequence[str], scale: float = 8.0) -> None:
        from rank_bm25 import BM25Okapi

        self.scale = scale
        self.corpus = [tokenize_tool_text(t) for t in tool_texts]
        self.bm25 = BM25Okapi(self.corpus)
        self.n_tools = len(tool_texts)

    def score_batch(self, queries: Sequence[str]) -> np.ndarray:
        out = np.empty((len(queries), self.n_tools), dtype=np.float64)
        for i, q in enumerate(queries):
            raw = np.asarray(self.bm25.get_scores(tokenize_tool_text(q)), dtype=np.float64)
            # Analytic monotone saturation preserving cross-query confidence
            out[i] = 1.0 - np.exp(-np.maximum(raw, 0.0) / self.scale)
        return np.clip(out, 0.0, 1.0)


class DenseRouter:
    """Dense Bi-Encoder retriever (BAAI/bge-small-en-v1.5 or all-MiniLM-L6-v2)."""

    def __init__(
        self,
        tool_texts: Sequence[str],
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 64,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.tool_emb = self.model.encode(
            list(tool_texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def score_batch(self, queries: Sequence[str], batch_size: int = 64) -> np.ndarray:
        q_list = list(queries)
        if "bge" in self.model_name.lower():
            q_list = [f"Represent this sentence for searching relevant tools: {q}" for q in q_list]
        q_emb = self.model.encode(
            q_list,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        cos = np.asarray(q_emb @ self.tool_emb.T, dtype=np.float64)
        # Map [-1, 1] -> [0, 1] preserving cross-query cosine confidence
        return np.clip((cos + 1.0) * 0.5, 0.0, 1.0)


class CrossEncoderRouter:
    """Cross-Encoder reranker (all tools for small |V|, or top-M dense prefilter)."""

    def __init__(
        self,
        tool_texts: Sequence[str],
        dense_scores: Optional[np.ndarray] = None,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        prefilter_m: int = 100,
        batch_size: int = 128,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tool_texts = list(tool_texts)
        self.n_tools = len(tool_texts)
        self.prefilter_m = prefilter_m
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, device=device)
        self.dense_scores = dense_scores

    def score_batch(
        self, queries: Sequence[str], dense_scores: Optional[np.ndarray] = None
    ) -> np.ndarray:
        ds = dense_scores if dense_scores is not None else self.dense_scores
        out = np.zeros((len(queries), self.n_tools), dtype=np.float64)

        if self.n_tools <= self.prefilter_m or ds is None:
            cand_lists = [np.arange(self.n_tools) for _ in queries]
        else:
            cand_lists = [
                np.argpartition(ds[i], -self.prefilter_m)[-self.prefilter_m :]
                for i in range(len(queries))
            ]
            # Strictly below reranked [0.10, 1.0] floor so un-reranked tail never inverts top-M
            out[:] = 0.09 * ds

        pairs = []
        pair_meta = []
        for i, q in enumerate(queries):
            q_short = q[:350]
            for tid in cand_lists[i]:
                pairs.append((q_short, self.tool_texts[int(tid)][:450]))
                pair_meta.append((i, int(tid)))

        logits = np.asarray(
            self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False),
            dtype=np.float64,
        )
        probs = 1.0 / (1.0 + np.exp(-np.clip((logits + 7.0) / 3.0, -20.0, 20.0)))
        for (i, tid), p in zip(pair_meta, probs):
            out[i, tid] = 0.10 + 0.90 * float(p)
        return np.clip(out, 0.0, 1.0)
