"""Week-2 diagnostic: Clause-Max + Server-Affinity + Bidirectional G + Log-AddCQR across all 5 benchmarks."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from calibrate_toolbox.benchmarks import (
    BenchmarkDataset,
    BenchmarkQuery,
    load_bfcl_multiturn,
    load_livemcpbench,
    load_mcpbench,
    load_taskbench,
    load_toolhop,
)
from calibrate_toolbox.graph import (
    ToolGraph,
    candidate_set,
    critical_threshold,
    propagate_scores_batch,
)
from calibrate_toolbox.graph_builder import (
    build_bidirectional_workflow_graph,
    build_causal_empirical_graph,
    build_schema_io_graph,
    merge_tool_graphs,
)
from calibrate_toolbox.offline_crc import calibrate_offline_crc
from calibrate_toolbox.routers import BM25Router, tokenize_tool_text

CACHE_DIR = Path(__file__).resolve().parent.parent / "results" / "scores_cache"

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[\r\n]+|(?<=[.!?;])\s+|,\s+(?:and\s+then|then|next|after\s+that|finally)\s+|\s+(?:and\s+then|after\s+that)\s+)",
    flags=re.IGNORECASE,
)


def split_clauses(text: str, max_clauses: int = 8) -> List[str]:
    parts = [p.strip(" ,;") for p in _CLAUSE_SPLIT_RE.split(text.strip()) if p and len(p.strip()) >= 8]
    # Deduplicate while preserving order, keeping full query first
    seen = {text.strip()}
    out = [text.strip()]
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
        if len(out) >= max_clauses:
            break
    return out


def make_sub_dataset(ds: BenchmarkDataset, queries: Sequence[BenchmarkQuery]) -> BenchmarkDataset:
    return BenchmarkDataset(
        name=ds.name,
        tool_names=ds.tool_names,
        tool_servers=ds.tool_servers,
        server_names=ds.server_names,
        tool_texts=ds.tool_texts,
        tool_tokens=ds.tool_tokens,
        tool_io_inputs=ds.tool_io_inputs,
        tool_io_outputs=ds.tool_io_outputs,
        queries=list(queries),
        domain_graph_edges=ds.domain_graph_edges,
    )


def build_clause_scores(
    ds: BenchmarkDataset,
    queries: Sequence[BenchmarkQuery],
    dense_st,
    bm25: BM25Router,
    raw_dense: np.ndarray,
    raw_bm25: np.ndarray,
    w_clause: float = 0.98,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[str]], np.ndarray, np.ndarray]:
    """Compute leak-free Clause-Max dense/BM25 scores + clause-diversity statistics."""
    tool_texts = ds.tool_texts
    tool_emb = dense_st.encode(
        tool_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )

    all_clauses: List[str] = []
    q_clause_slices: List[Tuple[int, int]] = []
    clauses_per_q: List[List[str]] = []
    for q in queries:
        cls_list = split_clauses(q.query_text)
        clauses_per_q.append(cls_list)
        start = len(all_clauses)
        all_clauses.extend(cls_list)
        q_clause_slices.append((start, len(all_clauses)))

    prefixed = [f"Represent this sentence for searching relevant tools: {c}" for c in all_clauses]
    c_emb = dense_st.encode(prefixed, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    c_dense_all = np.clip((np.asarray(c_emb @ tool_emb.T, dtype=np.float64) + 1.0) * 0.5, 0.0, 1.0)
    c_bm25_all = bm25.score_batch(all_clauses)

    n_q = len(queries)
    n_v = ds.num_tools
    clause_dense = np.empty((n_q, n_v), dtype=np.float64)
    clause_bm25 = np.empty((n_q, n_v), dtype=np.float64)
    distinct_top1_tools = np.zeros(n_q, dtype=np.float64)
    distinct_top1_srvs = np.zeros(n_q, dtype=np.float64)

    for i, (st, en) in enumerate(q_clause_slices):
        sub_d = c_dense_all[st:en]
        sub_b = c_bm25_all[st:en]
        # Full query at index 0, sub-clauses at 1:
        if len(sub_d) > 1:
            max_sub_d = np.max(sub_d[1:], axis=0)
            clause_dense[i] = np.maximum(raw_dense[i], w_clause * max_sub_d)
            max_sub_b = np.max(sub_b[1:], axis=0)
            clause_bm25[i] = np.maximum(raw_bm25[i], w_clause * max_sub_b)
        else:
            clause_dense[i] = raw_dense[i]
            clause_bm25[i] = raw_bm25[i]

        top_tools = np.argmax(sub_d, axis=1)
        distinct_top1_tools[i] = float(len(set(int(t) for t in top_tools)))
        distinct_top1_srvs[i] = float(len(set(int(ds.tool_servers[int(t)]) for t in top_tools)))

    # Compute zero-shot server affinity boost (max tool score on each server)
    unique_srvs = np.unique(ds.tool_servers)
    srv_aff = np.zeros_like(clause_dense)
    srv_idx_list = [np.flatnonzero(ds.tool_servers == m) for m in unique_srvs]
    for idx_arr in srv_idx_list:
        m_max = np.max(clause_dense[:, idx_arr], axis=1, keepdims=True)
        srv_aff[:, idx_arr] = m_max

    return clause_dense, clause_bm25, srv_aff, clauses_per_q, distinct_top1_tools, distinct_top1_srvs


def normalize_row_minmax(mat: np.ndarray) -> np.ndarray:
    lo = np.min(mat, axis=1, keepdims=True)
    hi = np.max(mat, axis=1, keepdims=True)
    return (mat - lo) / np.maximum(1e-9, hi - lo)


def extract_query_features(
    queries: Sequence[BenchmarkQuery],
    prop_scores: np.ndarray,
    tool_servers: np.ndarray,
    clauses_per_q: List[List[str]],
    distinct_top1_tools: np.ndarray,
    distinct_top1_srvs: np.ndarray,
) -> np.ndarray:
    """Strictly pre-execution features of (query, propagated scores) with zero label leakage."""
    n_q, n_v = prop_scores.shape
    feats = []
    conj_re = re.compile(r"\b(and|then|after|next|also|finally|while|thence)\b", re.I)

    for i, q in enumerate(queries):
        qt = q.query_text
        s = prop_scores[i]
        order = np.argsort(s)[::-1]
        sd = s[order]
        srvs_desc = tool_servers[order]

        top1 = float(sd[0])
        top2 = float(sd[min(1, n_v - 1)])
        top3 = float(sd[min(2, n_v - 1)])
        top5 = float(sd[min(4, n_v - 1)])
        top10 = float(sd[min(9, n_v - 1)])
        top20 = float(sd[min(19, n_v - 1)])
        top40 = float(sd[min(39, n_v - 1)])
        med = float(np.median(sd))

        # Effective entropy rank at two temperatures
        z15 = (sd - top1) * 15.0
        p15 = np.exp(z15)
        p15 /= np.sum(p15)
        ent15 = float(np.exp(-np.sum(p15 * np.log(np.maximum(1e-12, p15)))))

        z30 = (sd - top1) * 30.0
        p30 = np.exp(z30)
        p30 /= np.sum(p30)
        ent30 = float(np.exp(-np.sum(p30 * np.log(np.maximum(1e-12, p30)))))

        n_srv_5 = float(len(set(int(x) for x in srvs_desc[: min(5, n_v)])))
        n_srv_10 = float(len(set(int(x) for x in srvs_desc[: min(10, n_v)])))
        n_srv_25 = float(len(set(int(x) for x in srvs_desc[: min(25, n_v)])))

        # Normalized mass counts above delta below top1
        c_03 = float(np.sum(sd >= top1 - 0.03))
        c_06 = float(np.sum(sd >= top1 - 0.06))
        c_10 = float(np.sum(sd >= top1 - 0.10))
        c_18 = float(np.sum(sd >= top1 - 0.18))

        n_words = float(len(qt.split()))
        n_clauses = float(len(clauses_per_q[i]))
        n_conj = float(len(conj_re.findall(qt)))

        feats.append(
            [
                np.log1p(len(qt)),
                np.log1p(n_words),
                n_clauses,
                qt.count(",") + qt.count("\n"),
                n_conj,
                distinct_top1_tools[i],
                distinct_top1_srvs[i],
                top1,
                top1 - top2,
                top1 - top3,
                top1 - top5,
                top1 - top10,
                top1 - top20,
                top1 - top40,
                top1 - med,
                float(np.std(sd)),
                np.log1p(ent15),
                np.log1p(ent30),
                n_srv_5,
                n_srv_10,
                n_srv_25,
                np.log1p(c_03),
                np.log1p(c_06),
                np.log1p(c_10),
                np.log1p(c_18),
            ]
        )
    return np.asarray(feats, dtype=np.float64)


def required_ranks(scores_mat: np.ndarray, needed_masks: np.ndarray) -> np.ndarray:
    """1-indexed minimum top-k required to cover needed_masks[i]."""
    n_q, n_v = scores_mat.shape
    k_req = np.empty(n_q, dtype=np.float64)
    for i in range(n_q):
        order = np.argsort(scores_mat[i])[::-1]
        inv_rank = np.empty(n_v, dtype=np.int64)
        inv_rank[order] = np.arange(1, n_v + 1)
        need = needed_masks[i]
        k_req[i] = float(np.max(inv_rank[need])) if np.any(need) else 0.0
    return k_req


def equal_miss_fixed_k(
    raw_scores: np.ndarray,
    needed_masks: np.ndarray,
    tool_tokens: np.ndarray,
    target_miss: float,
) -> Tuple[int, float, float]:
    """Find smallest integer k on test scores with miss <= target_miss (plus exact tokens)."""
    n_q, n_v = raw_scores.shape
    k_req = required_ranks(raw_scores, needed_masks)
    best_k = n_v
    best_miss = 0.0
    best_tok = float(np.sum(tool_tokens))

    # Pre-sort descending once
    orders = np.argsort(raw_scores, axis=1)[:, ::-1]
    cum_tok = np.cumsum(tool_tokens[orders], axis=1)
    for k in range(1, n_v + 1):
        miss = float(np.mean(k_req > k))
        tok = float(np.mean(cum_tok[:, k - 1]))
        if miss <= target_miss + 1e-12:
            best_k, best_miss, best_tok = k, miss, tok
            break
    return best_k, best_miss, best_tok


def eval_score_matrix(
    scores_mat: np.ndarray,
    needed_masks: np.ndarray,
    tool_tokens: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, float]:
    cal_tau_stars = np.array(
        [critical_threshold(scores_mat[i], needed_masks[i]) for i in cal_idx],
        dtype=np.float64,
    )
    tau_hat = calibrate_offline_crc(cal_tau_stars, alpha=alpha)
    test_scores = scores_mat[test_idx]
    test_need = needed_masks[test_idx]
    misses = []
    toks = []
    for j in range(len(test_idx)):
        sel = candidate_set(test_scores[j], tau_hat)
        misses.append(0.0 if np.all(sel[test_need[j]]) else 1.0)
        toks.append(float(np.sum(tool_tokens[sel])))
    return {
        "tau": tau_hat,
        "miss": float(np.mean(misses)),
        "tokens": float(np.mean(toks)),
    }


def make_log_addcqr_scores(
    prop_scores: np.ndarray,
    log_k_pred: np.ndarray,
    center: float = 0.75,
    scale: float = 0.15,
) -> np.ndarray:
    """Nested Log-Space Additive CQR score matrix in [0, 1]."""
    n_q, n_v = prop_scores.shape
    out = np.empty((n_q, n_v), dtype=np.float64)
    log1p_ranks = np.log1p(np.arange(n_v, dtype=np.float64))
    for i in range(n_q):
        order = np.argsort(prop_scores[i])[::-1]
        inv_rank = np.empty(n_v, dtype=np.int64)
        inv_rank[order] = np.arange(n_v, dtype=np.int64)
        diff = log1p_ranks[inv_rank] - log_k_pred[i]
        out[i] = np.clip(center - scale * diff, 0.0, 1.0)
    return out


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
    print("=" * 118)
    print("WEEK-2 DIAGNOSTIC: Clause-Max + Hybrid + Bidirectional G_bi + Log-AddCQR (Strict 3-Way Zero-Leakage Splits)")
    print("=" * 118)

    for slug, name, loader in specs:
        ds = loader()
        z = np.load(CACHE_DIR / f"{slug}.npz")
        sel_idx = z["sel_idx"]
        raw_dense = np.asarray(z["dense"], dtype=np.float64)
        raw_bm25 = np.asarray(z["bm25"], dtype=np.float64)
        queries = [ds.queries[int(i)] for i in sel_idx]
        ds_sub = make_sub_dataset(ds, queries)
        needed_masks = np.array([ds_sub.needed_mask(q) for q in queries], dtype=bool)
        n_q = len(queries)

        bm25 = BM25Router(ds.tool_texts)
        cl_dense, cl_bm25, srv_aff, cl_lists, d_top1, d_srvs = build_clause_scores(
            ds_sub, queries, dense_st, bm25, raw_dense, raw_bm25, w_clause=0.98
        )

        # Row-normalized hybrid score + server affinity
        hybrid_cl = (
            0.72 * normalize_row_minmax(cl_dense)
            + 0.20 * normalize_row_minmax(cl_bm25)
            + 0.08 * normalize_row_minmax(srv_aff)
        )
        hybrid_cl = np.clip(hybrid_cl, 0.0, 1.0)

        # Measure raw rank diagnostics
        kr_raw = required_ranks(raw_dense, needed_masks)
        kr_cld = required_ranks(cl_dense, needed_masks)
        kr_hyb = required_ranks(hybrid_cl, needed_masks)

        print(f"\n[{name}] V={ds.num_tools}, M={len(set(ds.tool_servers.tolist()))}, Q={n_q}, FullTok={int(np.sum(ds.tool_tokens))}")
        print(
            f"  Rank@90/Med/Mean | raw_dense: {np.percentile(kr_raw, 90):.1f} / {np.median(kr_raw):.1f} / {np.mean(kr_raw):.1f}"
            f" | clause_dense: {np.percentile(kr_cld, 90):.1f} / {np.median(kr_cld):.1f} / {np.mean(kr_cld):.1f}"
            f" | clause_hybrid: {np.percentile(kr_hyb, 90):.1f} / {np.median(kr_hyb):.1f} / {np.mean(kr_hyb):.1f}"
        )

        # Zero-shot centered G_io (weighted + optional mild bidirectional=0.80)
        g_io = build_schema_io_graph(ds_sub, dense_model=dense_st, top_k_in=2, sim_threshold=0.52, weighted=True, sem_floor=0.45, bidirectional_weight=0.75)

        # Strict 3-way splits: train_graph (34%), cal (30%), test (36%)
        n_splits = 25 if n_q >= 300 else 30
        n_tr = max(20, int(0.34 * n_q))
        n_cal = max(20, int(0.30 * n_q))

        methods = [
            "Raw+G_empty",
            "Hyb+G_empty",
            "Hyb+G_io",
            "Hyb+G_bi",
            "LogCQR(Pre-G_bi)",
            "LogCQR(Post-G_bi)",
            "LinCQR(Post-G_bi)",
        ]
        res_store = {m: {"miss": [], "tok": [], "fix_tok": [], "fix_k": []} for m in methods}
        g_bi_edges_cnt = []

        for sp in range(n_splits):
            perm = rng.permutation(n_q)
            tr_idx = perm[:n_tr]
            cal_idx = perm[n_tr : n_tr + n_cal]
            te_idx = perm[n_tr + n_cal :]

            # Learn bidirectional workflow graph ONLY on tr_idx
            g_bi = build_bidirectional_workflow_graph(
                ds_sub,
                tr_idx,
                min_cond_prob=0.22 if n_q >= 300 else 0.30,
                smooth=1.0,
                max_partners_per_seed=3,
                include_cooccurrence=True,
                cooccur_min_prob=0.32 if n_q >= 300 else 0.40,
                weighted=True,
                weight_power=0.45,
                hard_threshold=0.80,
            )
            g_hyb = merge_tool_graphs(g_bi, g_io, scale_factors=[1.0, 0.85])
            g_bi_edges_cnt.append(len(g_bi.edges))

            s_raw = raw_dense
            s_hyb = hybrid_cl
            s_gio = propagate_scores_batch(hybrid_cl, g_io)
            s_gbi = propagate_scores_batch(hybrid_cl, g_hyb)

            # Features & GBR predictors fit strictly on tr_idx (zero cal/test leakage)
            feats = extract_query_features(queries, s_gbi, ds_sub.tool_servers, cl_lists, d_top1, d_srvs)
            feats_no_g = extract_query_features(queries, hybrid_cl, ds_sub.tool_servers, cl_lists, d_top1, d_srvs)

            y_k_post = required_ranks(s_gbi, needed_masks)
            y_k_pre = required_ranks(hybrid_cl, needed_masks)

            # Train GBR quantile=0.85 on log1p(k) for Post-G_bi
            gbr_log_post = GradientBoostingRegressor(
                loss="quantile", alpha=0.85, n_estimators=80, max_depth=3, min_samples_leaf=5, random_state=sp
            )
            gbr_log_post.fit(feats[tr_idx], np.log1p(y_k_post[tr_idx]))
            pred_log_post = gbr_log_post.predict(feats)

            # Train GBR quantile=0.85 on raw k for Linear AddCQR (Post-G_bi)
            gbr_lin_post = GradientBoostingRegressor(
                loss="quantile", alpha=0.85, n_estimators=80, max_depth=3, min_samples_leaf=5, random_state=sp
            )
            gbr_lin_post.fit(feats[tr_idx], y_k_post[tr_idx])
            pred_lin_post = gbr_lin_post.predict(feats)

            # Pre-G_bi adaptive LogCQR -> propagate on G_hyb afterwards!
            gbr_log_pre = GradientBoostingRegressor(
                loss="quantile", alpha=0.85, n_estimators=80, max_depth=3, min_samples_leaf=5, random_state=sp
            )
            gbr_log_pre.fit(feats_no_g[tr_idx], np.log1p(y_k_pre[tr_idx]))
            pred_log_pre = gbr_log_pre.predict(feats_no_g)
            s_pre_logcqr = make_log_addcqr_scores(hybrid_cl, pred_log_pre, center=0.75, scale=0.14)
            s_pre_logcqr_prop = propagate_scores_batch(s_pre_logcqr, g_hyb)

            s_post_logcqr = make_log_addcqr_scores(s_gbi, pred_log_post, center=0.75, scale=0.14)

            # Linear AddCQR score matrix
            s_post_lincqr = np.empty_like(s_gbi)
            n_v = ds.num_tools
            for i in range(n_q):
                order = np.argsort(s_gbi[i])[::-1]
                inv_r = np.empty(n_v, dtype=np.int64)
                inv_r[order] = np.arange(n_v, dtype=np.int64)
                s_post_lincqr[i] = np.clip(0.5 + (pred_lin_post[i] - inv_r) / (2.0 * n_v), 0.0, 1.0)

            cand_mats = {
                "Raw+G_empty": s_raw,
                "Hyb+G_empty": s_hyb,
                "Hyb+G_io": s_gio,
                "Hyb+G_bi": s_gbi,
                "LogCQR(Pre-G_bi)": s_pre_logcqr_prop,
                "LogCQR(Post-G_bi)": s_post_logcqr,
                "LinCQR(Post-G_bi)": s_post_lincqr,
            }

            test_raw_hyb = hybrid_cl[te_idx]
            test_need = needed_masks[te_idx]

            for m_label, mat in cand_mats.items():
                ev = eval_score_matrix(mat, needed_masks, ds_sub.tool_tokens, cal_idx, te_idx, alpha=0.10)
                fk, fmiss, ftok = equal_miss_fixed_k(
                    raw_dense[te_idx] if m_label == "Raw+G_empty" else test_raw_hyb,
                    test_need,
                    ds_sub.tool_tokens,
                    ev["miss"],
                )
                res_store[m_label]["miss"].append(ev["miss"])
                res_store[m_label]["tok"].append(ev["tokens"])
                res_store[m_label]["fix_tok"].append(ftok)
                res_store[m_label]["fix_k"].append(fk)

        print(f"  Avg G_bi edges={np.mean(g_bi_edges_cnt):.1f}, G_io edges={len(g_io.edges)}")
        print(f"  {'Method':20s} | {'Miss':>6s} | {'Tok':>8s} | {'EqMissFixTok':>12s} | {'Fix_k':>5s} | {'Savings vs EqFix':>16s}")
        for m_label in methods:
            mm = float(np.mean(res_store[m_label]["miss"]))
            mt = float(np.mean(res_store[m_label]["tok"]))
            ft = float(np.mean(res_store[m_label]["fix_tok"]))
            fk = float(np.mean(res_store[m_label]["fix_k"]))
            sav = 100.0 * (1.0 - mt / max(1e-9, ft))
            print(f"  {m_label:20s} | {mm:6.3f} | {mt:8.1f} | {ft:12.1f} | {fk:5.1f} | {sav:+15.1f}%")

    print(f"\nDiagnostic completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
