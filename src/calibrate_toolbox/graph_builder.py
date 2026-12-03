"""Leak-free dependency graph builders (causal workflow & zero-shot schema I/O)."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .benchmarks import BenchmarkDataset
from .graph import ToolGraph
from .routers import tokenize_tool_text


def build_causal_empirical_graph(
    dataset: BenchmarkDataset,
    train_indices: Sequence[int],
    min_count: int = 1,
    min_cond_prob: float = 0.05,
    weighted: bool = False,
) -> ToolGraph:
    """Build G purely from gold edges inside `train_indices` (zero test leakage)."""
    edge_counts: Counter[Tuple[int, int]] = Counter()
    target_counts: Counter[int] = Counter()

    for idx in train_indices:
        q = dataset.queries[int(idx)]
        for u in q.needed_indices:
            target_counts[int(u)] += 1
        for u, v in set(q.gold_edges):
            if u != v:
                edge_counts[(int(u), int(v))] += 1

    edges: List[Tuple[int, int]] = []
    weights: List[float] = []
    for (u, v), cnt in sorted(edge_counts.items()):
        if cnt < min_count:
            continue
        cond_p = cnt / max(1, target_counts[v])
        if cond_p >= min_cond_prob:
            edges.append((u, v))
            weights.append(float(min(1.0, cond_p ** 0.5)) if weighted else 1.0)

    return ToolGraph(
        num_tools=dataset.num_tools,
        edges=edges,
        weights=weights if weighted else None,
        tool_servers=dataset.tool_servers,
        tool_tokens=dataset.tool_tokens,
    )


def build_bidirectional_workflow_graph(
    dataset: BenchmarkDataset,
    train_indices: Sequence[int],
    min_count: Optional[int] = None,
    min_cond_prob: float = 0.25,
    smooth: float = 1.0,
    max_partners_per_seed: int = 3,
    include_cooccurrence: bool = True,
    cooccur_min_prob: Optional[float] = None,
    weighted: bool = True,
    weight_power: float = 0.5,
    hard_threshold: float = 0.85,
) -> ToolGraph:
    """Build a bidirectional workflow graph strictly from `train_indices` (zero leakage).

    Real multi-step agents frequently rank upstream/source tools high while missing
    downstream continuation tools (or vice versa). This builder captures BOTH:
    - Backward prerequisite edges (u -> v): P(u in N(q) | v in N(q)) on gold DAG edges.
    - Forward continuation edges (v -> u): P(v in N(q) | u in N(q)) on gold DAG edges.
    - Optional same-task co-occurrence edges at a stricter threshold `cooccur_min_prob`.

    Tarjan SCC condensation + Prop. 1 guarantees exact O(|V|+|E|) propagation and
    distribution-free validity even when cycles are present.
    """
    n = dataset.num_tools
    if n == 0 or len(train_indices) == 0:
        return ToolGraph(
            num_tools=n,
            edges=(),
            tool_servers=dataset.tool_servers,
            tool_tokens=dataset.tool_tokens,
        )

    eff_min_count = (2 if len(train_indices) >= 120 else 1) if min_count is None else int(min_count)
    eff_cooc_prob = (
        max(min_cond_prob + 0.10, 0.35) if cooccur_min_prob is None else float(cooccur_min_prob)
    )

    tool_freq: Counter[int] = Counter()
    edge_pair_cnt: Counter[Tuple[int, int]] = Counter()
    cooc_pair_cnt: Counter[Tuple[int, int]] = Counter()

    for idx in train_indices:
        q = dataset.queries[int(idx)]
        needed = sorted({int(x) for x in q.needed_indices if 0 <= int(x) < n})
        for u in needed:
            tool_freq[u] += 1
        for u, v in set(q.gold_edges):
            u_i, v_i = int(u), int(v)
            if u_i != v_i and 0 <= u_i < n and 0 <= v_i < n:
                # Backward prerequisite (v triggers u) and forward continuation (u triggers v).
                edge_pair_cnt[(u_i, v_i)] += 1
                edge_pair_cnt[(v_i, u_i)] += 1
        if include_cooccurrence and len(needed) > 1:
            for i, a in enumerate(needed):
                for b in needed[i + 1 :]:
                    cooc_pair_cnt[(a, b)] += 1
                    cooc_pair_cnt[(b, a)] += 1

    # Gather candidate partners per trigger node `v` and keep top `max_partners_per_seed`.
    by_trigger: Dict[int, List[Tuple[float, int, int]]] = {}
    all_pairs = set(edge_pair_cnt.keys()) | (set(cooc_pair_cnt.keys()) if include_cooccurrence else set())
    for partner, trigger in all_pairs:
        trig_cnt = tool_freq[trigger]
        if trig_cnt == 0:
            continue
        direct_cnt = edge_pair_cnt.get((partner, trigger), 0)
        cooc_cnt = cooc_pair_cnt.get((partner, trigger), 0)
        cnt = max(direct_cnt, cooc_cnt)
        if cnt < eff_min_count:
            continue

        denom = float(trig_cnt) + float(smooth)
        p_direct = direct_cnt / denom
        p_cooc = cooc_cnt / denom if include_cooccurrence else 0.0

        passes = (direct_cnt >= eff_min_count and p_direct >= min_cond_prob) or (
            include_cooccurrence and cooc_cnt >= eff_min_count and p_cooc >= eff_cooc_prob
        )
        if not passes:
            continue

        cond_p = max(p_direct, p_cooc)
        by_trigger.setdefault(trigger, []).append((cond_p, cnt, partner))

    edges: List[Tuple[int, int]] = []
    weights: List[float] = []
    for trigger in sorted(by_trigger):
        cands = sorted(by_trigger[trigger], key=lambda item: (-item[0], -item[1], item[2]))
        if max_partners_per_seed > 0:
            cands = cands[:max_partners_per_seed]
        for cond_p, _, partner in cands:
            edges.append((partner, trigger))
            if not weighted:
                weights.append(1.0)
            elif cond_p >= hard_threshold:
                weights.append(1.0)
            else:
                weights.append(float(np.clip(cond_p ** weight_power, 0.1, 0.99)))

    return ToolGraph(
        num_tools=n,
        edges=edges,
        weights=weights if weighted else None,
        tool_servers=dataset.tool_servers,
        tool_tokens=dataset.tool_tokens,
    )


def merge_tool_graphs(
    *graphs: ToolGraph,
    scale_factors: Optional[Sequence[float]] = None,
) -> ToolGraph:
    """Merge multiple graphs on the same tool universe by taking max scaled edge weight."""
    if not graphs:
        raise ValueError("At least one graph is required")
    n = graphs[0].num_tools
    if scale_factors is not None and len(scale_factors) != len(graphs):
        raise ValueError("scale_factors length must match graphs length")

    merged: Dict[Tuple[int, int], float] = {}
    all_one = True
    for g_idx, g in enumerate(graphs):
        if g.num_tools != n:
            raise ValueError("All merged graphs must share the same num_tools")
        scale = 1.0 if scale_factors is None else float(scale_factors[g_idx])
        if scale <= 0.0:
            continue
        for u in range(n):
            for v, w in g._adj_out[u]:
                eff_w = float(min(1.0, w * scale))
                if eff_w <= 0.0:
                    continue
                if eff_w < 1.0:
                    all_one = False
                if (u, v) not in merged or eff_w > merged[(u, v)]:
                    merged[(u, v)] = eff_w

    edges = sorted(merged.keys())
    weights = None if all_one else [merged[e] for e in edges]
    return ToolGraph(
        num_tools=n,
        edges=edges,
        weights=weights,
        tool_servers=graphs[0].tool_servers,
        tool_tokens=graphs[0].tool_tokens,
    )


def build_schema_io_graph(
    dataset: BenchmarkDataset,
    dense_model=None,
    top_k_in: int = 2,
    sim_threshold: float = 0.55,
    weighted: bool = True,
    same_server_bonus: float = 0.10,
    sem_floor: float = 0.45,
    bidirectional_weight: float = 0.0,
) -> ToolGraph:
    """Zero-shot I/O signature dependency graph built strictly from tool schemas.

    Connects u -> v when u's output/capability text matches v's input-parameter signature
    (with optional lexical parameter overlap and intra-server affinity). Uses ZERO query logs.
    Semantic cosine similarity is floored at `sem_floor` so background phrase similarity
    does not create spurious hubs across unrelated tools.
    """
    n = dataset.num_tools
    if n == 0:
        return ToolGraph(num_tools=0)

    # Lexical Jaccard on parameter/IO tokens
    in_toks = [set(tokenize_tool_text(s)) for s in dataset.tool_io_inputs]
    out_toks = [set(tokenize_tool_text(s)) for s in dataset.tool_io_outputs]
    lex = np.zeros((n, n), dtype=np.float64)
    for u in range(n):
        if not out_toks[u]:
            continue
        for v in range(n):
            if u == v or not in_toks[v]:
                continue
            inter = len(out_toks[u] & in_toks[v])
            if inter > 0:
                lex[u, v] = inter / float(np.sqrt(len(out_toks[u]) * len(in_toks[v])))

    if dense_model is not None:
        out_emb = dense_model.encode(
            dataset.tool_io_outputs, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        in_emb = dense_model.encode(
            dataset.tool_io_inputs, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        sem = np.asarray(out_emb @ in_emb.T, dtype=np.float64)
        denom = max(1e-6, 1.0 - float(sem_floor))
        sem_norm = np.clip((sem - float(sem_floor)) / denom, 0.0, 1.0)
        score_mat = 0.65 * sem_norm + 0.35 * lex
    else:
        score_mat = lex

    same_srv = dataset.tool_servers[:, None] == dataset.tool_servers[None, :]
    score_mat = score_mat + same_server_bonus * same_srv.astype(np.float64)
    np.fill_diagonal(score_mat, -1.0)

    edge_map: Dict[Tuple[int, int], float] = {}
    for v in range(n):
        col = score_mat[:, v]
        top_u = np.argsort(col)[::-1][:top_k_in]
        for u in top_u:
            sc = float(col[u])
            if sc >= sim_threshold:
                w = float(min(0.95, sc)) if weighted else 1.0
                if (int(u), int(v)) not in edge_map or w > edge_map[(int(u), int(v))]:
                    edge_map[(int(u), int(v))] = w
                if bidirectional_weight > 0.0:
                    w_rev = float(min(0.95, w * bidirectional_weight)) if weighted else 1.0
                    if (int(v), int(u)) not in edge_map or w_rev > edge_map[(int(v), int(u))]:
                        edge_map[(int(v), int(u))] = w_rev

    edges = sorted(edge_map.keys())
    weights = [edge_map[e] for e in edges] if weighted else None

    return ToolGraph(
        num_tools=n,
        edges=edges,
        weights=weights,
        tool_servers=dataset.tool_servers,
        tool_tokens=dataset.tool_tokens,
    )
