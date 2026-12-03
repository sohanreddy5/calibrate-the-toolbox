"""Tool dependency graph representation and O(|V|+|E|) score propagation."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


@dataclass
class ToolGraph:
    """Directed tool dependency graph G = (V, E, w).

    Edge (u -> v) indicates that tool `v` depends on tool `u`'s output.
    """

    num_tools: int
    edges: Sequence[Tuple[int, int]] = ()
    weights: Optional[Sequence[float]] = None
    tool_servers: Optional[np.ndarray] = None
    tool_tokens: Optional[np.ndarray] = None
    _adj_out: List[List[Tuple[int, float]]] = field(init=False, repr=False)
    _adj_in: List[List[Tuple[int, float]]] = field(init=False, repr=False)
    _is_unweighted: bool = field(init=False, repr=False)
    _scc_id: np.ndarray = field(init=False, repr=False)
    _scc_nodes: List[List[int]] = field(init=False, repr=False)
    _scc_dag_out: List[List[int]] = field(init=False, repr=False)
    _desc_matrix: Optional[np.ndarray] = field(init=False, default=None, repr=False)
    _weight_rows: Optional[List[Tuple[np.ndarray, np.ndarray]]] = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if self.num_tools < 0:
            raise ValueError("num_tools must be non-negative")
        if self.tool_servers is None:
            self.tool_servers = np.zeros(self.num_tools, dtype=np.int64)
        else:
            self.tool_servers = np.asarray(self.tool_servers, dtype=np.int64)
            if self.tool_servers.shape != (self.num_tools,):
                raise ValueError("tool_servers shape mismatch")

        if self.tool_tokens is None:
            self.tool_tokens = np.ones(self.num_tools, dtype=np.float64)
        else:
            self.tool_tokens = np.asarray(self.tool_tokens, dtype=np.float64)
            if self.tool_tokens.shape != (self.num_tools,):
                raise ValueError("tool_tokens shape mismatch")

        self._adj_out = [[] for _ in range(self.num_tools)]
        self._adj_in = [[] for _ in range(self.num_tools)]

        if self.weights is not None and len(self.weights) != len(self.edges):
            raise ValueError("weights length must match edges length")

        all_one = True
        seen: Dict[Tuple[int, int], float] = {}
        for idx, (u, v) in enumerate(self.edges):
            if not (0 <= u < self.num_tools and 0 <= v < self.num_tools):
                raise ValueError(f"Edge ({u}, {v}) out of bounds for {self.num_tools} tools")
            w = 1.0 if self.weights is None else float(self.weights[idx])
            if not (0.0 < w <= 1.0):
                raise ValueError(f"Edge weight must be in (0, 1], got {w}")
            if w < 1.0:
                all_one = False
            if (u, v) not in seen or w > seen[(u, v)]:
                seen[(u, v)] = w

        self._is_unweighted = all_one
        for (u, v), w in seen.items():
            self._adj_out[u].append((v, w))
            self._adj_in[v].append((u, w))

        self._build_scc_condensation()

    def _build_scc_condensation(self) -> None:
        """Iterative Tarjan SCC decomposition for O(|V|+|E|) propagation."""
        n = self.num_tools
        index_counter = 0
        indices = [-1] * n
        lowlink = [0] * n
        on_stack = [False] * n
        tarjan_stack: List[int] = []
        sccs: List[List[int]] = []

        for start in range(n):
            if indices[start] != -1:
                continue
            call_stack: List[Tuple[int, int]] = [(start, 0)]
            indices[start] = lowlink[start] = index_counter
            index_counter += 1
            tarjan_stack.append(start)
            on_stack[start] = True

            while call_stack:
                u, edge_idx = call_stack[-1]
                neighbors = self._adj_out[u]
                if edge_idx < len(neighbors):
                    call_stack[-1] = (u, edge_idx + 1)
                    v, _ = neighbors[edge_idx]
                    if indices[v] == -1:
                        indices[v] = lowlink[v] = index_counter
                        index_counter += 1
                        tarjan_stack.append(v)
                        on_stack[v] = True
                        call_stack.append((v, 0))
                    elif on_stack[v]:
                        if indices[v] < lowlink[u]:
                            lowlink[u] = indices[v]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if lowlink[u] < lowlink[parent]:
                            lowlink[parent] = lowlink[u]
                    if lowlink[u] == indices[u]:
                        comp: List[int] = []
                        while True:
                            w = tarjan_stack.pop()
                            on_stack[w] = False
                            comp.append(w)
                            if w == u:
                                break
                        sccs.append(comp)

        # Tarjan produces SCCs in reverse topological order:
        # if edge u -> v crosses SCCs, scc(v) appears BEFORE scc(u).
        self._scc_nodes = sccs
        self._scc_id = np.empty(n, dtype=np.int64)
        for cid, comp in enumerate(sccs):
            for u in comp:
                self._scc_id[u] = cid

        num_c = len(sccs)
        dag_out: List[List[int]] = [[] for _ in range(num_c)]
        for cid, comp in enumerate(sccs):
            seen_targets: Set[int] = set()
            for u in comp:
                for v, _ in self._adj_out[u]:
                    tcid = int(self._scc_id[v])
                    if tcid != cid and tcid not in seen_targets:
                        seen_targets.add(tcid)
                        dag_out[cid].append(tcid)
        self._scc_dag_out = dag_out

    def _ensure_desc_matrix(self) -> np.ndarray:
        if self._desc_matrix is None:
            n = self.num_tools
            desc = np.eye(n, dtype=bool)
            for cid in range(len(self._scc_nodes)):
                comp = self._scc_nodes[cid]
                row = np.zeros(n, dtype=bool)
                row[comp] = True
                for tcid in self._scc_dag_out[cid]:
                    t_rep = self._scc_nodes[tcid][0]
                    row |= desc[t_rep]
                desc[comp] = row
            self._desc_matrix = desc
        return self._desc_matrix

    def _ensure_weight_rows(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Cache sparse non-zero rows of M[u, v] = max_{P: u~>v} prod_{e in P} w(e)."""
        if self._weight_rows is None:
            n = self.num_tools
            mat = np.eye(n, dtype=np.float64)
            edges_flat = [(u, v, w) for u in range(n) for v, w in self._adj_out[u]]
            if edges_flat:
                for _ in range(n):
                    changed = False
                    for u, v, w in edges_flat:
                        cand = mat[v] * w
                        mask = cand > mat[u]
                        if np.any(mask):
                            mat[u, mask] = cand[mask]
                            changed = True
                    if not changed:
                        break
            rows: List[Tuple[np.ndarray, np.ndarray]] = []
            for u in range(n):
                nz = np.flatnonzero(mat[u] > 0.0)
                rows.append((nz, mat[u, nz].copy()))
            self._weight_rows = rows
        return self._weight_rows

    def ancestors(self, seeds: Iterable[int]) -> np.ndarray:
        """Exact ancestor closure Anc_G(seeds) on unweighted graph structure."""
        if self.num_tools <= 1024:
            idx = np.asarray(list(seeds), dtype=np.int64)
            if idx.size == 0:
                return np.zeros(self.num_tools, dtype=bool)
            idx = idx[(idx >= 0) & (idx < self.num_tools)]
            if idx.size == 0:
                return np.zeros(self.num_tools, dtype=bool)
            desc = self._ensure_desc_matrix()
            return np.any(desc[:, idx], axis=1)

        visited = np.zeros(self.num_tools, dtype=bool)
        queue: List[int] = []
        for s in seeds:
            idx = int(s)
            if 0 <= idx < self.num_tools and not visited[idx]:
                visited[idx] = True
                queue.append(idx)
        head = 0
        while head < len(queue):
            v = queue[head]
            head += 1
            for u, _ in self._adj_in[v]:
                if not visited[u]:
                    visited[u] = True
                    queue.append(u)
        return visited


def propagate_scores(scores: np.ndarray, graph: ToolGraph) -> np.ndarray:
    """Compute propagated scores s_tilde_G(q, u) for all u in V.

    - Unweighted (w == 1): O(|V|+|E|) exact SCC + reverse-topological DP.
    - Weighted (w in (0, 1]): O((|V|+|E|) log |V|) exact max-product Dijkstra on G^rev.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.shape != (graph.num_tools,):
        raise ValueError(f"Expected scores shape ({graph.num_tools},), got {s.shape}")
    s_clipped = np.clip(s, 0.0, 1.0)
    n = graph.num_tools
    if n == 0:
        return s_clipped.copy()

    if graph._is_unweighted:
        if n <= 1024:
            desc = graph._ensure_desc_matrix()
            return np.max(desc * s_clipped[None, :], axis=1)

        num_c = len(graph._scc_nodes)
        scc_val = np.empty(num_c, dtype=np.float64)
        # Tarjan order is already reverse-topological: all outgoing targets have smaller cid.
        for cid in range(num_c):
            comp = graph._scc_nodes[cid]
            val = float(np.max(s_clipped[comp]))
            for tcid in graph._scc_dag_out[cid]:
                if scc_val[tcid] > val:
                    val = scc_val[tcid]
            scc_val[cid] = val
        return scc_val[graph._scc_id]

    if n <= 1024:
        rows = graph._ensure_weight_rows()
        best = np.empty(n, dtype=np.float64)
        for u, (nz, w_nz) in enumerate(rows):
            best[u] = float(np.max(s_clipped[nz] * w_nz))
        return best

    # Weighted max-product propagation via max-heap on G^rev for very large n
    best = s_clipped.copy()
    heap: List[Tuple[float, int]] = [(-float(best[v]), v) for v in range(n) if best[v] > 0.0]
    heapq.heapify(heap)
    while heap:
        neg_val, v = heapq.heappop(heap)
        val = -neg_val
        if val < best[v]:
            continue
        for u, w in graph._adj_in[v]:
            cand = val * w
            if cand > best[u]:
                best[u] = cand
                heapq.heappush(heap, (-cand, u))
    return best


def propagate_scores_batch(scores_matrix: np.ndarray, graph: ToolGraph) -> np.ndarray:
    """Vectorized batch propagation over (B, |V|) scores."""
    mat = np.asarray(scores_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != graph.num_tools:
        raise ValueError(f"Expected shape (B, {graph.num_tools}), got {mat.shape}")
    s_clipped = np.clip(mat, 0.0, 1.0)
    b, n = s_clipped.shape
    if b == 0 or n == 0:
        return s_clipped.copy()

    if graph._is_unweighted:
        num_c = len(graph._scc_nodes)
        scc_val = np.empty((b, num_c), dtype=np.float64)
        for cid in range(num_c):
            comp = graph._scc_nodes[cid]
            val = s_clipped[:, comp[0]].copy() if len(comp) == 1 else np.max(s_clipped[:, comp], axis=1)
            for tcid in graph._scc_dag_out[cid]:
                np.maximum(val, scc_val[:, tcid], out=val)
            scc_val[:, cid] = val
        return scc_val[:, graph._scc_id]

    if n <= 1024:
        rows = graph._ensure_weight_rows()
        out = np.empty_like(s_clipped)
        for u, (nz, w_nz) in enumerate(rows):
            if nz.size == 1:
                out[:, u] = s_clipped[:, int(nz[0])] * float(w_nz[0])
            else:
                out[:, u] = np.max(s_clipped[:, nz] * w_nz[None, :], axis=1)
        return out

    out = np.empty_like(s_clipped)
    for i in range(b):
        out[i] = propagate_scores(s_clipped[i], graph)
    return out


def candidate_set(propagated_scores: np.ndarray, tau: float) -> np.ndarray:
    """Return boolean mask of C_tau(q; G) matching Definition 1 exactly."""
    n = propagated_scores.shape[0]
    if tau <= 0.0:
        return np.ones(n, dtype=bool)
    if tau > 1.0:
        return np.zeros(n, dtype=bool)
    return propagated_scores >= tau


def critical_threshold(propagated_scores: np.ndarray, needed_mask: np.ndarray) -> float:
    """Return tau* = min_{u in N} s_tilde(q, u), or +inf if N is empty."""
    if not np.any(needed_mask):
        return float("inf")
    return float(np.min(propagated_scores[needed_mask]))


def loss_from_critical(
    tau: float,
    tau_star: float,
    propagated_scores: Optional[np.ndarray] = None,
    needed_mask: Optional[np.ndarray] = None,
    loss_type: str = "chain",
) -> float:
    """Evaluate exact 0-1 chain miss or fractional miss at threshold tau."""
    if loss_type == "chain":
        return 1.0 if tau > tau_star else 0.0
    if loss_type == "fractional":
        if needed_mask is None or propagated_scores is None:
            raise ValueError("fractional loss requires propagated_scores and needed_mask")
        n_req = int(np.sum(needed_mask))
        if n_req == 0:
            return 0.0
        covered = int(np.sum(candidate_set(propagated_scores, tau) & needed_mask))
        return 1.0 - (covered / n_req)
    raise ValueError(f"Unknown loss_type: {loss_type}")
