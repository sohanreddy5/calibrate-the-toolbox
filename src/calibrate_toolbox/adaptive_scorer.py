"""Causal Bayes-Hazard & streaming adaptive tool scoring with zero cal/test leakage."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .benchmarks import BenchmarkDataset, BenchmarkQuery
from .graph import ToolGraph, propagate_scores
from .graph_builder import merge_tool_graphs
from .online_router import CurveTrackedACIRouter, RouterConfig, StepResult
from .routers import BM25Router

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[\r\n]+|(?<=[.!?;])\s+|,\s+(?:and\s+then|then|next|after\s+that|finally)\s+|\s+(?:and\s+then|after\s+that)\s+)",
    flags=re.IGNORECASE,
)


def split_query_clauses(text: str, max_clauses: int = 10) -> List[str]:
    """Split a multi-step query into distinct sub-clauses while retaining full text first."""
    base = text.strip()
    parts = [p.strip(" ,;") for p in _CLAUSE_SPLIT_RE.split(base) if p and len(p.strip()) >= 8]
    seen = {base}
    out = [base]
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
        if len(out) >= max_clauses:
            break
    return out


def normalize_row_minmax(mat: np.ndarray) -> np.ndarray:
    """Linearly rescale each query row into [0, 1]."""
    lo = np.min(mat, axis=1, keepdims=True)
    hi = np.max(mat, axis=1, keepdims=True)
    return (mat - lo) / np.maximum(1e-9, hi - lo)


def _row_ranks(mat: np.ndarray) -> np.ndarray:
    n_q, n_v = mat.shape
    out = np.empty_like(mat, dtype=np.float64)
    for i in range(n_q):
        order = np.argsort(mat[i])[::-1]
        r = np.empty(n_v, dtype=np.float64)
        r[order] = np.arange(1, n_v + 1)
        out[i] = r
    return out


def _row_z(mat: np.ndarray) -> np.ndarray:
    mu = np.mean(mat, axis=1, keepdims=True)
    sd = np.maximum(1e-6, np.std(mat, axis=1, keepdims=True))
    return (mat - mu) / sd


def compute_server_affinity(scores: np.ndarray, tool_servers: np.ndarray) -> np.ndarray:
    """Zero-shot intra-server affinity from top-2 tool scores per server."""
    aff = np.zeros_like(scores, dtype=np.float64)
    for m in np.unique(tool_servers):
        idx = np.flatnonzero(tool_servers == m)
        vals = scores[:, idx]
        if vals.shape[1] >= 2:
            m_sc = np.mean(np.partition(vals, -2, axis=1)[:, -2:], axis=1, keepdims=True)
        else:
            m_sc = vals
        aff[:, idx] = m_sc
    return aff


def compute_clause_matrices(
    ds: BenchmarkDataset,
    queries: Sequence[BenchmarkQuery],
    dense_model,
    bm25: BM25Router,
    raw_dense: np.ndarray,
    raw_bm25: np.ndarray,
    use_bge_prefix: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute leak-free Clause-Max dense/BM25 matrices and per-clause rank hits."""
    tool_emb = dense_model.encode(
        ds.tool_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    all_clauses: List[str] = []
    slices: List[Tuple[int, int]] = []
    for q in queries:
        cls = split_query_clauses(q.query_text, max_clauses=10)
        st = len(all_clauses)
        all_clauses.extend(cls)
        slices.append((st, len(all_clauses)))

    c_in = (
        [f"Represent this sentence for searching relevant tools: {c}" for c in all_clauses]
        if use_bge_prefix
        else all_clauses
    )
    c_emb = dense_model.encode(c_in, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    c_d_all = np.clip((np.asarray(c_emb @ tool_emb.T, dtype=np.float64) + 1.0) * 0.5, 0.0, 1.0)
    c_b_all = bm25.score_batch(all_clauses)

    n_q, n_v = len(queries), ds.num_tools
    cl_d = np.empty((n_q, n_v), dtype=np.float64)
    cl_b = np.empty((n_q, n_v), dtype=np.float64)
    min_r_d = np.empty((n_q, n_v), dtype=np.float64)
    min_r_b = np.empty((n_q, n_v), dtype=np.float64)
    cl_top3 = np.zeros((n_q, n_v), dtype=np.float64)
    n_clauses = np.zeros(n_q, dtype=np.float64)
    dist_t1 = np.zeros(n_q, dtype=np.float64)
    dist_srv = np.zeros(n_q, dtype=np.float64)

    for i, (st, en) in enumerate(slices):
        sub_d = c_d_all[st:en]
        sub_b = c_b_all[st:en]
        n_clauses[i] = float(len(sub_d))
        cl_d[i] = np.max(sub_d, axis=0)
        cl_b[i] = np.max(sub_b, axis=0)

        best_rd = np.full(n_v, n_v, dtype=np.float64)
        best_rb = np.full(n_v, n_v, dtype=np.float64)
        hits = np.zeros(n_v, dtype=np.float64)
        t1s = []
        for l in range(len(sub_d)):
            ord_d = np.argsort(sub_d[l])[::-1]
            rk_d = np.empty(n_v, dtype=np.float64)
            rk_d[ord_d] = np.arange(1, n_v + 1)
            best_rd = np.minimum(best_rd, rk_d)
            hits[ord_d[: min(3, n_v)]] += 1.0
            t1s.append(int(ord_d[0]))

            ord_b = np.argsort(sub_b[l])[::-1]
            rk_b = np.empty(n_v, dtype=np.float64)
            rk_b[ord_b] = np.arange(1, n_v + 1)
            best_rb = np.minimum(best_rb, rk_b)

        min_r_d[i] = best_rd
        min_r_b[i] = best_rb
        cl_top3[i] = hits
        dist_t1[i] = float(len(set(t1s)))
        dist_srv[i] = float(len(set(int(ds.tool_servers[t]) for t in t1s)))

    srv_aff = compute_server_affinity(cl_d, ds.tool_servers)
    return {
        "raw_d": raw_dense,
        "raw_b": raw_bm25,
        "cl_d": cl_d,
        "cl_b": cl_b,
        "min_r_d": min_r_d,
        "min_r_b": min_r_b,
        "cl_top3": cl_top3,
        "srv_aff": srv_aff,
        "n_clauses": n_clauses,
        "dist_t1": dist_t1,
        "dist_srv": dist_srv,
    }


def build_pair_feature_tensor(
    mats: Dict[str, np.ndarray],
    ds: BenchmarkDataset,
    queries: Sequence[BenchmarkQuery],
    prop_mat: np.ndarray,
    strong_raw: Optional[np.ndarray] = None,
    strong_clause: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build strictly pre-execution (n_q, n_v, F) feature tensor with zero label leakage."""
    raw_d, cl_d, cl_b, srv_aff = mats["raw_d"], mats["cl_d"], mats["cl_b"], mats["srv_aff"]
    n_q, n_v = raw_d.shape

    rk_rd = _row_ranks(raw_d)
    rk_cd = _row_ranks(cl_d)
    rk_cb = _row_ranks(cl_b)
    rk_pr = _row_ranks(prop_mat)

    n_cl = np.broadcast_to(mats["n_clauses"][:, None], (n_q, n_v))
    d_t1 = np.broadcast_to(mats["dist_t1"][:, None], (n_q, n_v))
    d_sr = np.broadcast_to(mats["dist_srv"][:, None], (n_q, n_v))
    q_len = np.broadcast_to(
        np.log1p(np.array([len(q.query_text) for q in queries], dtype=np.float64))[:, None],
        (n_q, n_v),
    )
    n_high = np.broadcast_to(
        np.sum(cl_d >= np.max(cl_d, axis=1, keepdims=True) - 0.04, axis=1, keepdims=True),
        (n_q, n_v),
    )
    tok_norm = np.broadcast_to(
        (ds.tool_tokens / np.maximum(1.0, np.mean(ds.tool_tokens)))[None, :],
        (n_q, n_v),
    )

    cols = [
        raw_d,
        cl_d,
        cl_b,
        prop_mat,
        srv_aff,
        _row_z(raw_d),
        _row_z(cl_d),
        _row_z(cl_b),
        _row_z(prop_mat),
        _row_z(srv_aff),
        np.max(cl_d, axis=1, keepdims=True) - cl_d,
        np.max(prop_mat, axis=1, keepdims=True) - prop_mat,
        np.max(cl_b, axis=1, keepdims=True) - cl_b,
        1.0 / (1.0 + rk_rd),
        1.0 / (1.0 + rk_cd),
        1.0 / (1.0 + rk_cb),
        1.0 / (1.0 + rk_pr),
        np.log1p(rk_pr),
        1.0 / (1.0 + mats["min_r_d"]),
        1.0 / (1.0 + mats["min_r_b"]),
        mats["cl_top3"],
        n_cl,
        d_t1,
        d_sr,
        q_len,
        np.log1p(n_high),
        tok_norm,
    ]
    if strong_raw is not None and strong_clause is not None:
        srv_strong = compute_server_affinity(strong_clause, ds.tool_servers)
        cols.extend(
            [
                strong_raw,
                strong_clause,
                srv_strong,
                _row_z(strong_raw),
                _row_z(strong_clause),
                np.max(strong_clause, axis=1, keepdims=True) - strong_clause,
                1.0 / (1.0 + _row_ranks(strong_raw)),
                1.0 / (1.0 + _row_ranks(strong_clause)),
            ]
        )
    return np.stack(cols, axis=-1)


def _fit_predict_prob(
    X_tr: np.ndarray, y_tr: np.ndarray, X_eval: np.ndarray, seed: int = 0
) -> np.ndarray:
    if len(y_tr) == 0 or int(np.sum(y_tr)) < 5 or int(np.sum(1 - y_tr)) < 5:
        return np.full(X_eval.shape[0], 0.10, dtype=np.float64)
    if X_tr.shape[0] >= 10000:
        clf = HistGradientBoostingClassifier(
            max_iter=110,
            max_depth=4,
            learning_rate=0.07,
            min_samples_leaf=25,
            l2_regularization=2.5,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        return np.clip(clf.predict_proba(X_eval)[:, 1], 0.0, 1.0)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_ev_s = scaler.transform(X_eval)
    clf = LogisticRegression(C=0.20, max_iter=500)
    clf.fit(X_tr_s, y_tr)
    return np.clip(clf.predict_proba(X_ev_s)[:, 1], 0.0, 1.0)


class CausalBayesHazardScorer:
    """Inductive per-(q,v) Bayes-Hazard scorer trained strictly on `tr_idx` (zero cal/test leakage)."""

    def __init__(self, cost_gamma: float = 0.35, blend_small_n: float = 0.35, seed: int = 0) -> None:
        self.cost_gamma = cost_gamma
        self.blend_small_n = blend_small_n
        self.seed = seed

    def fit_predict_oof(
        self,
        X_3d: np.ndarray,
        needed_masks: np.ndarray,
        tr_idx: np.ndarray,
        prior_scores: np.ndarray,
        tool_tokens: np.ndarray,
    ) -> np.ndarray:
        """Fit strictly on `tr_idx`, use OOF to center logit-hazard scale, score all queries."""
        n_q, n_v, feat_dim = X_3d.shape
        rel_tok = (tool_tokens / np.maximum(1.0, np.mean(tool_tokens)))[None, :] ** self.cost_gamma

        kf = KFold(n_splits=min(4, len(tr_idx)), shuffle=True, random_state=self.seed)
        oof_p = np.zeros((len(tr_idx), n_v), dtype=np.float64)
        for tr_f, va_f in kf.split(tr_idx):
            i_tr, i_va = tr_idx[tr_f], tr_idx[va_f]
            pr = _fit_predict_prob(
                X_3d[i_tr].reshape(-1, feat_dim),
                needed_masks[i_tr].reshape(-1).astype(np.int64),
                X_3d[i_va].reshape(-1, feat_dim),
                seed=self.seed,
            ).reshape(len(i_va), n_v)
            if len(tr_idx) < 100:
                pr = (1.0 - self.blend_small_n) * pr + self.blend_small_n * (prior_scores[i_va] ** 2)
            oof_p[va_f] = pr

        p_full = _fit_predict_prob(
            X_3d[tr_idx].reshape(-1, feat_dim),
            needed_masks[tr_idx].reshape(-1).astype(np.int64),
            X_3d.reshape(n_q * n_v, feat_dim),
            seed=self.seed,
        ).reshape(n_q, n_v)
        if len(tr_idx) < 100:
            p_full = (1.0 - self.blend_small_n) * p_full + self.blend_small_n * (prior_scores ** 2)

        haz_oof = -np.log(np.clip(1.0 - oof_p, 1e-6, 1.0)) / rel_tok
        log_haz_oof = np.log(np.maximum(1e-8, haz_oof))
        crit = np.asarray(
            [
                float(np.min(log_haz_oof[k, needed_masks[idx]]))
                for k, idx in enumerate(tr_idx)
                if np.any(needed_masks[idx])
            ],
            dtype=np.float64,
        )
        mu0 = float(np.quantile(crit, 0.12)) if len(crit) else -4.5
        sc = max(0.75, float(np.std(crit)) * 0.85) if len(crit) else 1.5

        haz_all = -np.log(np.clip(1.0 - p_full, 1e-6, 1.0)) / rel_tok
        log_haz_all = np.log(np.maximum(1e-8, haz_all))
        return 1.0 / (1.0 + np.exp(-np.clip((log_haz_all - mu0) / sc, -15.0, 15.0)))


@dataclass
class StreamingStepOutput:
    step_result: StepResult
    base_scores: np.ndarray
    learned_weight: float


class StreamingCausalBayesHazardRouter:
    """Zero-prior streaming online wrapper around CurveTrackedACIRouter.

    Learns the per-(q,v) Bayes-Hazard scorer strictly from observed runtime feedback
    inside `aud_mask` ONLY on audited rounds (A_t == 1), preserving F_{t-1}-measurability
    (Theorem 1), graph-invariance (Prop 1), and zero unaudited label leakage.
    """

    def __init__(
        self,
        router_config: RouterConfig,
        cost_gamma: float = 0.35,
        refit_every_audits: int = 4,
        warmup_audits: int = 6,
        learn_graph_online: bool = False,
        min_edge_count: int = 2,
        min_edge_prob: float = 0.45,
        seed: int = 0,
    ) -> None:
        self.router = CurveTrackedACIRouter(router_config, seed=seed)
        self.cost_gamma = cost_gamma
        self.refit_every_audits = refit_every_audits
        self.warmup_audits = warmup_audits
        self.learn_graph_online = learn_graph_online
        self.min_edge_count = min_edge_count
        self.min_edge_prob = min_edge_prob
        self.seed = seed

        self._aud_X: List[np.ndarray] = []
        self._aud_y: List[np.ndarray] = []
        self._aud_rel_tok: List[np.ndarray] = []
        self._scaler: Optional[StandardScaler] = None
        self._clf: Optional[LogisticRegression] = None
        self._mu0: float = -3.0
        self._scale: float = 1.5
        self._n_audits: int = 0
        self._aud_tool_freq: Counter[int] = Counter()
        self._aud_pair_freq: Counter[Tuple[int, int]] = Counter()
        self._learned_graph: Optional[ToolGraph] = None

    def notify_server_schemas(self, server_hashes: Dict[int, str]) -> List[int]:
        """Forward MCP server schema-hash checks to the underlying drift-triggered router."""
        return self.router.notify_server_schemas(server_hashes)

    def _predict_base_scores(
        self, X_q: np.ndarray, prior_q: np.ndarray, tool_tokens: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        if self._clf is None or self._scaler is None:
            return np.clip(prior_q, 0.0, 1.0), 0.0

        X_s = self._scaler.transform(X_q)
        p_hat = np.clip(self._clf.predict_proba(X_s)[:, 1], 0.0, 1.0)
        rel_tok = (tool_tokens / np.maximum(1.0, np.mean(tool_tokens))) ** self.cost_gamma
        haz = -np.log(np.clip(1.0 - p_hat, 1e-6, 1.0)) / rel_tok
        log_haz = np.log(np.maximum(1e-8, haz))
        s_haz = 1.0 / (1.0 + np.exp(-np.clip((log_haz - self._mu0) / self._scale, -15.0, 15.0)))

        blend = min(1.0, float(self._n_audits) / max(1.0, float(self.warmup_audits * 2)))
        return np.clip(blend * s_haz + (1.0 - blend) * prior_q, 0.0, 1.0), blend

    def _rebuild_online_graph(self, base_graph: ToolGraph) -> ToolGraph:
        n = base_graph.num_tools
        by_trig: Dict[int, List[Tuple[float, int]]] = {}
        for (partner, trigger), cnt in self._aud_pair_freq.items():
            if cnt < self.min_edge_count:
                continue
            denom = float(self._aud_tool_freq[trigger]) + 2.0
            cond_p = cnt / denom
            if cond_p >= self.min_edge_prob:
                by_trig.setdefault(trigger, []).append((cond_p, partner))

        edges: List[Tuple[int, int]] = []
        weights: List[float] = []
        for trig, cands in sorted(by_trig.items()):
            for cond_p, partner in sorted(cands, reverse=True)[:2]:
                edges.append((partner, trig))
                weights.append(1.0 if cond_p >= 0.80 else float(min(0.95, cond_p ** 0.5)))

        if not edges:
            return base_graph
        g_aud = ToolGraph(
            num_tools=n,
            edges=edges,
            weights=weights,
            tool_servers=base_graph.tool_servers,
            tool_tokens=base_graph.tool_tokens,
        )
        return merge_tool_graphs(g_aud, base_graph, scale_factors=[1.0, 0.85])

    def step(
        self,
        X_q: np.ndarray,
        prior_q: np.ndarray,
        graph: ToolGraph,
        needed_mask: np.ndarray,
        agent_sim_fn=None,
    ) -> StreamingStepOutput:
        active_graph = self._learned_graph if (self.learn_graph_online and self._learned_graph is not None) else graph
        base_scores, w_learn = self._predict_base_scores(X_q, prior_q, active_graph.tool_tokens)
        sr = self.router.step(base_scores, active_graph, needed_mask, agent_sim_fn=agent_sim_fn)

        if sr.audited:
            self._n_audits += 1
            aud_idx = np.flatnonzero(sr.aud_mask)
            obs_n = needed_mask & sr.aud_mask
            if self.learn_graph_online and np.any(obs_n):
                obs_list = sorted(int(u) for u in np.flatnonzero(obs_n))
                for u in obs_list:
                    self._aud_tool_freq[u] += 1
                for i, u in enumerate(obs_list):
                    for v in obs_list[i + 1 :]:
                        self._aud_pair_freq[(u, v)] += 1
                        self._aud_pair_freq[(v, u)] += 1
            if aud_idx.size > 0:
                rel_tok_all = (
                    active_graph.tool_tokens / np.maximum(1.0, np.mean(active_graph.tool_tokens))
                ) ** self.cost_gamma
                self._aud_X.append(np.asarray(X_q[aud_idx], dtype=np.float64).copy())
                self._aud_y.append(np.asarray(obs_n[aud_idx], dtype=np.int64).copy())
                self._aud_rel_tok.append(np.asarray(rel_tok_all[aud_idx], dtype=np.float64).copy())

            if self._n_audits >= self.warmup_audits and (
                self._clf is None or self._n_audits % self.refit_every_audits == 0
            ):
                if self.learn_graph_online:
                    self._learned_graph = self._rebuild_online_graph(graph)
                X_buf = np.vstack(self._aud_X)
                y_buf = np.concatenate(self._aud_y)
                rt_buf = np.concatenate(self._aud_rel_tok)
                if int(np.sum(y_buf)) >= 5 and int(np.sum(1 - y_buf)) >= 5:
                    was_untrained = self._clf is None
                    scaler = StandardScaler()
                    X_buf_s = scaler.fit_transform(X_buf)
                    clf = LogisticRegression(C=0.25, max_iter=300)
                    clf.fit(X_buf_s, y_buf)
                    self._scaler = scaler
                    self._clf = clf
                    # Re-center threshold midpoint from seen audited positives cleanly
                    p_buf = np.clip(clf.predict_proba(X_buf_s)[:, 1], 0.0, 1.0)
                    pos_mask = y_buf == 1
                    if np.any(pos_mask):
                        haz_pos = -np.log(np.clip(1.0 - p_buf[pos_mask], 1e-6, 1.0)) / rt_buf[pos_mask]
                        lh_pos = np.log(np.maximum(1e-8, haz_pos))
                        self._mu0 = float(np.quantile(lh_pos, 0.15))
                        self._scale = max(0.75, float(np.std(lh_pos)) * 0.85)
                    # Gently decay pure-prior warm-up records once learned scorer activates
                    if was_untrained and self.router.audit_records:
                        self.router.audit_records = [
                            (r_i, ts, nw * 0.35, srvs)
                            for (r_i, ts, nw, srvs) in self.router.audit_records
                        ]
                        self.router._rec_w = [rec[2] for rec in self.router.audit_records]

        return StreamingStepOutput(step_result=sr, base_scores=base_scores, learned_weight=w_learn)
