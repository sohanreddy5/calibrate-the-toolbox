"""Test Per-(q,v) Bayes-Hazard Conformal Risk Control (with min_clause_rank + G_bi) across all 5 benchmarks."""

from __future__ import annotations

import time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from calibrate_toolbox.benchmarks import (
    load_bfcl_multiturn,
    load_livemcpbench,
    load_mcpbench,
    load_taskbench,
    load_toolhop,
)
from calibrate_toolbox.graph import candidate_set, critical_threshold, propagate_scores_batch
from calibrate_toolbox.graph_builder import build_bidirectional_workflow_graph, build_schema_io_graph, merge_tool_graphs
from calibrate_toolbox.offline_crc import calibrate_offline_crc
from calibrate_toolbox.routers import BM25Router
from scripts.test_clause_cqr_week2 import (
    CACHE_DIR,
    equal_miss_fixed_k,
    make_sub_dataset,
    normalize_row_minmax,
    split_clauses,
)


def compute_rich_clause_matrices(ds, queries, dense_st, bm25, raw_dense, raw_bm25):
    """Return dense/bm25 clause-max, min_clause_rank, clause_top3_hits, srv_aff, and query stats."""
    tool_emb = dense_st.encode(ds.tool_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    all_clauses = []
    slices = []
    for q in queries:
        cls = split_clauses(q.query_text, max_clauses=10)
        st = len(all_clauses)
        all_clauses.extend(cls)
        slices.append((st, len(all_clauses)))

    prefixed = [f"Represent this sentence for searching relevant tools: {c}" for c in all_clauses]
    c_emb = dense_st.encode(prefixed, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    c_d_all = np.clip((np.asarray(c_emb @ tool_emb.T, dtype=np.float64) + 1.0) * 0.5, 0.0, 1.0)
    c_b_all = bm25.score_batch(all_clauses)

    n_q, n_v = len(queries), ds.num_tools
    cl_d = np.empty((n_q, n_v), dtype=np.float64)
    cl_b = np.empty((n_q, n_v), dtype=np.float64)
    min_cl_rank_d = np.empty((n_q, n_v), dtype=np.float64)
    min_cl_rank_b = np.empty((n_q, n_v), dtype=np.float64)
    cl_top3_hits = np.zeros((n_q, n_v), dtype=np.float64)
    n_clauses = np.zeros(n_q, dtype=np.float64)
    dist_top1_tools = np.zeros(n_q, dtype=np.float64)
    dist_top1_srvs = np.zeros(n_q, dtype=np.float64)

    for i, (st, en) in enumerate(slices):
        sub_d = c_d_all[st:en]
        sub_b = c_b_all[st:en]
        n_clauses[i] = float(len(sub_d))
        cl_d[i] = np.max(sub_d, axis=0)
        cl_b[i] = np.max(sub_b, axis=0)

        best_r_d = np.full(n_v, n_v, dtype=np.float64)
        best_r_b = np.full(n_v, n_v, dtype=np.float64)
        hits = np.zeros(n_v, dtype=np.float64)
        t1s = []
        for l in range(len(sub_d)):
            ord_d = np.argsort(sub_d[l])[::-1]
            rk_d = np.empty(n_v, dtype=np.float64)
            rk_d[ord_d] = np.arange(1, n_v + 1)
            best_r_d = np.minimum(best_r_d, rk_d)
            hits[ord_d[:3]] += 1.0
            t1s.append(int(ord_d[0]))

            ord_b = np.argsort(sub_b[l])[::-1]
            rk_b = np.empty(n_v, dtype=np.float64)
            rk_b[ord_b] = np.arange(1, n_v + 1)
            best_r_b = np.minimum(best_r_b, rk_b)

        min_cl_rank_d[i] = best_r_d
        min_cl_rank_b[i] = best_r_b
        cl_top3_hits[i] = hits
        dist_top1_tools[i] = float(len(set(t1s)))
        dist_top1_srvs[i] = float(len(set(int(ds.tool_servers[t]) for t in t1s)))

    # Zero-shot server affinity (mean of top-2 scores on each server)
    srv_aff = np.zeros((n_q, n_v), dtype=np.float64)
    for m in np.unique(ds.tool_servers):
        idx = np.flatnonzero(ds.tool_servers == m)
        vals = cl_d[:, idx]
        if vals.shape[1] >= 2:
            top2 = np.partition(vals, -2, axis=1)[:, -2:]
            m_score = np.mean(top2, axis=1, keepdims=True)
        else:
            m_score = vals
        srv_aff[:, idx] = m_score

    return {
        "raw_d": raw_dense,
        "raw_b": raw_bm25,
        "cl_d": cl_d,
        "cl_b": cl_b,
        "min_r_d": min_cl_rank_d,
        "min_r_b": min_cl_rank_b,
        "cl_top3": cl_top3_hits,
        "srv_aff": srv_aff,
        "n_clauses": n_clauses,
        "dist_t1": dist_top1_tools,
        "dist_srv": dist_top1_srvs,
    }


def _row_ranks(mat: np.ndarray) -> np.ndarray:
    n_q, n_v = mat.shape
    out = np.empty_like(mat)
    for i in range(n_q):
        ord_i = np.argsort(mat[i])[::-1]
        r = np.empty(n_v, dtype=np.float64)
        r[ord_i] = np.arange(1, n_v + 1)
        out[i] = r
    return out


def _row_z(mat: np.ndarray) -> np.ndarray:
    mu = np.mean(mat, axis=1, keepdims=True)
    sd = np.maximum(1e-6, np.std(mat, axis=1, keepdims=True))
    return (mat - mu) / sd


def build_pair_features(mats: dict, ds, queries, prop_mat: np.ndarray) -> np.ndarray:
    """Build (Q*V, F) strictly pre-execution pairwise features for (q, v)."""
    raw_d = mats["raw_d"]
    raw_b = mats["raw_b"]
    cl_d = mats["cl_d"]
    cl_b = mats["cl_b"]
    srv_aff = mats["srv_aff"]

    n_q, n_v = raw_d.shape
    rk_raw_d = _row_ranks(raw_d)
    rk_cl_d = _row_ranks(cl_d)
    rk_cl_b = _row_ranks(cl_b)
    rk_prop = _row_ranks(prop_mat)

    z_rd = _row_z(raw_d)
    z_cd = _row_z(cl_d)
    z_cb = _row_z(cl_b)
    z_pr = _row_z(prop_mat)
    z_srv = _row_z(srv_aff)

    gap_cd = np.max(cl_d, axis=1, keepdims=True) - cl_d
    gap_pr = np.max(prop_mat, axis=1, keepdims=True) - prop_mat
    gap_cb = np.max(cl_b, axis=1, keepdims=True) - cl_b

    # Global query complexity indicators broadcast over V
    n_cl = np.broadcast_to(mats["n_clauses"][:, None], (n_q, n_v))
    d_t1 = np.broadcast_to(mats["dist_t1"][:, None], (n_q, n_v))
    d_sr = np.broadcast_to(mats["dist_srv"][:, None], (n_q, n_v))
    q_len = np.broadcast_to(np.log1p(np.array([len(q.query_text) for q in queries]))[:, None], (n_q, n_v))
    n_high_d = np.broadcast_to(np.sum(cl_d >= np.max(cl_d, axis=1, keepdims=True) - 0.04, axis=1, keepdims=True), (n_q, n_v))

    tok_norm = np.broadcast_to((ds.tool_tokens / np.maximum(1.0, np.mean(ds.tool_tokens)))[None, :], (n_q, n_v))

    cols = [
        raw_d,
        cl_d,
        cl_b,
        prop_mat,
        srv_aff,
        z_rd,
        z_cd,
        z_cb,
        z_pr,
        z_srv,
        gap_cd,
        gap_pr,
        gap_cb,
        1.0 / (1.0 + rk_raw_d),
        1.0 / (1.0 + rk_cl_d),
        1.0 / (1.0 + rk_cl_b),
        1.0 / (1.0 + rk_prop),
        np.log1p(rk_prop),
        1.0 / (1.0 + mats["min_r_d"]),
        1.0 / (1.0 + mats["min_r_b"]),
        mats["cl_top3"],
        n_cl,
        d_t1,
        d_sr,
        q_len,
        np.log1p(n_high_d),
        tok_norm,
    ]
    return np.stack(cols, axis=-1).reshape(n_q * n_v, len(cols))


def main() -> None:
    t0 = time.time()
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dense_st = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)

    specs = [
        ("taskbench_pooled", "TaskBench-Pooled", lambda: load_taskbench("pooled")),
        ("toolhop", "ToolHop", load_toolhop),
        ("bfcl_multiturn", "BFCL-MultiTurn", load_bfcl_multiturn),
        ("livemcpbench", "LiveMCPBench", load_livemcpbench),
        ("mcpbench", "MCP-Bench", load_mcpbench),
    ]

    rng = np.random.default_rng(2027)
    for slug, name, loader in specs:
        ds = loader()
        z = np.load(CACHE_DIR / f"{slug}.npz")
        sel_idx = z["sel_idx"]
        raw_dense = np.asarray(z["dense"], dtype=np.float64)
        raw_bm25 = np.asarray(z["bm25"], dtype=np.float64)
        queries = [ds.queries[int(i)] for i in sel_idx]
        ds_sub = make_sub_dataset(ds, queries)
        needed_masks = np.array([ds_sub.needed_mask(q) for q in queries], dtype=bool)
        bm25 = BM25Router(ds.tool_texts)

        mats = compute_rich_clause_matrices(ds_sub, queries, dense_st, bm25, raw_dense, raw_bm25)
        hyb = (
            0.70 * normalize_row_minmax(mats["cl_d"])
            + 0.22 * normalize_row_minmax(mats["cl_b"])
            + 0.08 * normalize_row_minmax(mats["srv_aff"])
        )
        g_io = build_schema_io_graph(
            ds_sub, dense_model=dense_st, top_k_in=2, sim_threshold=0.52, weighted=True, sem_floor=0.45, bidirectional_weight=0.75
        )

        n_q, n_v = len(queries), ds.num_tools
        n_splits = 15 if n_q >= 300 else 20
        n_tr = max(20, int(0.34 * n_q))
        n_cal = max(20, int(0.30 * n_q))

        labels = ["Hyb+G_bi", "BayesProb", "BayesHazard(tok)", "Bayes+PropG"]
        store = {lb: {"miss": [], "tok": [], "ftok_hyb": [], "ftok_raw": []} for lb in labels}

        for sp in range(n_splits):
            perm = rng.permutation(n_q)
            tr, cal, te = perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :]

            w_flag = slug in ("mcpbench", "bfcl_multiturn")
            g_bi = build_bidirectional_workflow_graph(
                ds_sub,
                tr,
                min_cond_prob=0.22 if w_flag else (0.32 if n_q >= 300 else 0.42),
                max_partners_per_seed=3 if w_flag else 2,
                weighted=w_flag,
            )
            g_use = merge_tool_graphs(g_bi, g_io, scale_factors=[1.0, 0.85])
            s_g = propagate_scores_batch(hyb, g_use)

            X_all = build_pair_features(mats, ds_sub, queries, s_g)
            X_3d = X_all.reshape(n_q, n_v, -1)
            X_tr = X_3d[tr].reshape(len(tr) * n_v, -1)
            y_tr = needed_masks[tr].reshape(len(tr) * n_v).astype(np.int64)

            if len(tr) >= 120:
                clf = HistGradientBoostingClassifier(
                    max_iter=100,
                    max_depth=4,
                    learning_rate=0.07,
                    min_samples_leaf=25,
                    l2_regularization=2.0,
                    random_state=sp,
                )
                clf.fit(X_tr, y_tr)
                p_hat = clf.predict_proba(X_all)[:, 1].reshape(n_q, n_v)
            else:
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                X_all_s = scaler.transform(X_all)
                clf = LogisticRegression(C=0.25, max_iter=500, class_weight=None)
                clf.fit(X_tr_s, y_tr)
                p_hat = clf.predict_proba(X_all_s)[:, 1].reshape(n_q, n_v)

            # Map Bayes hazard ratio to [0, 1] while preserving nesting:
            # 1) Direct calibrated probability score s = p_hat^(1/3) so well-spread in (0, 1]
            s_prob = np.clip(p_hat ** 0.35, 0.0, 1.0)
            # 2) Token-cost-aware Neyman-Pearson score: -log(1 - p) / (tok / mean_tok)^0.35
            rel_tok = (ds_sub.tool_tokens / np.maximum(1.0, np.mean(ds_sub.tool_tokens)))[None, :] ** 0.35
            haz = -np.log(np.clip(1.0 - p_hat, 1e-6, 1.0)) / rel_tok
            s_haz = np.clip(1.0 - np.exp(-2.5 * haz) ** 0.45, 0.0, 1.0)
            # 3) Graph closure over Bayes probability score (Preserves Prop 1 directly!)
            s_prob_g = propagate_scores_batch(s_prob, g_bi)

            for lb, mat in [("Hyb+G_bi", s_g), ("BayesProb", s_prob), ("BayesHazard(tok)", s_haz), ("Bayes+PropG", s_prob_g)]:
                taus = np.array([critical_threshold(mat[i], needed_masks[i]) for i in cal], dtype=np.float64)
                tau_hat = calibrate_offline_crc(taus, alpha=0.10)
                misses = []
                toks = []
                for idx_t in te:
                    sel = candidate_set(mat[idx_t], tau_hat)
                    misses.append(0.0 if np.all(sel[needed_masks[idx_t]]) else 1.0)
                    toks.append(float(np.sum(ds_sub.tool_tokens[sel])))
                mm = float(np.mean(misses))
                mt = float(np.mean(toks))
                _, _, ft_h = equal_miss_fixed_k(hyb[te], needed_masks[te], ds_sub.tool_tokens, mm)
                _, _, ft_r = equal_miss_fixed_k(raw_dense[te], needed_masks[te], ds_sub.tool_tokens, mm)
                store[lb]["miss"].append(mm)
                store[lb]["tok"].append(mt)
                store[lb]["ftok_hyb"].append(ft_h)
                store[lb]["ftok_raw"].append(ft_r)

        print(f"\n[{name}] V={n_v}, Q={n_q}, splits={n_splits}")
        for lb in labels:
            mm = np.mean(store[lb]["miss"])
            mt = np.mean(store[lb]["tok"])
            fth = np.mean(store[lb]["ftok_hyb"])
            ftr = np.mean(store[lb]["ftok_raw"])
            print(
                f"  {lb:16s} | miss={mm:.3f} | tok={mt:8.1f} | FixHyb={fth:8.1f} ({100*(1-mt/fth):+5.1f}%) | FixRaw={ftr:8.1f} ({100*(1-mt/ftr):+5.1f}%)"
            )

    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
