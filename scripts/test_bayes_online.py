"""Test BayesHazard+PropG (offline + causal online CurveTrackedACIRouter with amortized audits)."""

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
from calibrate_toolbox.online_router import CurveTrackedACIRouter, RouterConfig
from calibrate_toolbox.routers import BM25Router
from scripts.test_clause_cqr_week2 import CACHE_DIR, equal_miss_fixed_k, make_sub_dataset, normalize_row_minmax
from scripts.test_bayes_conformal import build_pair_features, compute_rich_clause_matrices


def hazard_from_probs(p_hat: np.ndarray, tool_tokens: np.ndarray, gamma: float = 0.35) -> np.ndarray:
    rel_tok = (tool_tokens / np.maximum(1.0, np.mean(tool_tokens)))[None, :] ** gamma
    haz = -np.log(np.clip(1.0 - p_hat, 1e-6, 1.0)) / rel_tok
    return np.clip(1.0 - np.exp(-2.5 * haz) ** 0.45, 0.0, 1.0)


def fit_predict_bayes(X_tr: np.ndarray, y_tr: np.ndarray, X_all: np.ndarray, prior_scores: np.ndarray, seed: int) -> np.ndarray:
    """Fit regularized Bayes probability predictor with smooth prior blending on tiny sample sizes."""
    n_pos = int(np.sum(y_tr))
    if len(y_tr) == 0 or n_pos < 5:
        return np.clip(prior_scores, 0.0, 1.0)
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
        p_raw = clf.predict_proba(X_all)[:, 1]
    else:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_all_s = scaler.transform(X_all)
        clf = LogisticRegression(C=0.20, max_iter=500)
        clf.fit(X_tr_s, y_tr)
        p_raw = clf.predict_proba(X_all_s)[:, 1]
    return np.clip(p_raw, 0.0, 1.0)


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

        labels = ["BayesHaz", "BayesHaz+PropG", "Online_ModeA(p=0.05)", "Online_ModeB(p=0.05)"]
        store = {lb: {"miss": [], "tok": [], "amort_tok": [], "ftok_hyb": [], "ftok_raw": [], "ref_miss": []} for lb in labels}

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

            p_raw = fit_predict_bayes(X_tr, y_tr, X_all, s_g.reshape(-1), seed=sp).reshape(n_q, n_v)
            # Blend slight regularizer with s_g on very tiny datasets for stability
            if len(tr) < 100:
                p_hat = 0.65 * p_raw + 0.35 * (s_g ** 2)
            else:
                p_hat = p_raw

            s_haz = hazard_from_probs(p_hat, ds_sub.tool_tokens, gamma=0.35)
            s_haz_g = propagate_scores_batch(s_haz, g_bi)

            # 1-2. Offline exact calibration evaluations
            for lb, mat in [("BayesHaz", s_haz), ("BayesHaz+PropG", s_haz_g)]:
                taus = np.array([critical_threshold(mat[i], needed_masks[i]) for i in cal], dtype=np.float64)
                tau_hat = calibrate_offline_crc(taus, alpha=0.10)
                misses, toks = [], []
                for idx_t in te:
                    sel = candidate_set(mat[idx_t], tau_hat)
                    misses.append(0.0 if np.all(sel[needed_masks[idx_t]]) else 1.0)
                    toks.append(float(np.sum(ds_sub.tool_tokens[sel])))
                mm, mt = float(np.mean(misses)), float(np.mean(toks))
                _, _, ft_h = equal_miss_fixed_k(hyb[te], needed_masks[te], ds_sub.tool_tokens, mm)
                _, _, ft_r = equal_miss_fixed_k(raw_dense[te], needed_masks[te], ds_sub.tool_tokens, mm)
                store[lb]["miss"].append(mm)
                store[lb]["tok"].append(mt)
                store[lb]["amort_tok"].append(mt)
                store[lb]["ftok_hyb"].append(ft_h)
                store[lb]["ftok_raw"].append(ft_r)

            # 3-4. Online Curve-Tracked ACI over cal+te stream (or warm-started on cal taus, online over te)
            stream_idx = np.concatenate([cal, te])
            k_sup = max(50, int(0.35 * n_v)) if slug in ("toolhop", "livemcpbench", "mcpbench") else min(50, n_v)
            for mode_lbl, mode_name in [("Online_ModeA(p=0.05)", "mode_a"), ("Online_ModeB(p=0.05)", "mode_b")]:
                # Initialize tau_init cleanly from unlabelled 50th-percentile density or 0.5
                cfg = RouterConfig(
                    alpha=0.10,
                    eta=0.04,
                    p_min=0.05,
                    mode=mode_name,
                    use_curve_tracker=True,
                    use_control_variate=True,
                    use_closure=True,
                    tau_init=0.45,
                    k_sup=k_sup,
                    enable_drift_trigger=False,
                    escalate_on_miss_signal=False,
                )
                router = CurveTrackedACIRouter(cfg, seed=sp)
                misses, sel_toks, amort_toks, ref_misses = [], [], [], []
                # Run across stream_idx; measure evaluation on second half (te part, causal!)
                n_warm = len(cal)
                for step_i, q_idx in enumerate(stream_idx):
                    sr = router.step(s_haz[q_idx], g_bi, needed_masks[q_idx])
                    if step_i >= n_warm:
                        misses.append(sr.true_loss)
                        sel_toks.append(sr.selected_tokens)
                        amort_toks.append(sr.amortized_tokens)
                        ref_misses.append(sr.ref_miss if sr.audited else 0.0)
                mm = float(np.mean(misses))
                mt = float(np.mean(sel_toks))
                amt = float(np.mean(amort_toks))
                _, _, ft_h = equal_miss_fixed_k(hyb[te], needed_masks[te], ds_sub.tool_tokens, mm)
                _, _, ft_r = equal_miss_fixed_k(raw_dense[te], needed_masks[te], ds_sub.tool_tokens, mm)
                store[mode_lbl]["miss"].append(mm)
                store[mode_lbl]["tok"].append(mt)
                store[mode_lbl]["amort_tok"].append(amt)
                store[mode_lbl]["ftok_hyb"].append(ft_h)
                store[mode_lbl]["ftok_raw"].append(ft_r)

        print(f"\n[{name}] V={n_v}, Q={n_q}, k_sup={max(50, int(0.35 * n_v)) if slug in ('toolhop', 'livemcpbench', 'mcpbench') else min(50, n_v)}")
        for lb in labels:
            mm = np.mean(store[lb]["miss"])
            mt = np.mean(store[lb]["tok"])
            amt = np.mean(store[lb]["amort_tok"])
            fth = np.mean(store[lb]["ftok_hyb"])
            ftr = np.mean(store[lb]["ftok_raw"])
            print(
                f"  {lb:20s} | miss={mm:.3f} | sel={mt:8.1f} | amort={amt:8.1f} | net_vs_FixHyb={100*(1-amt/fth):+5.1f}% | net_vs_FixRaw={100*(1-amt/ftr):+5.1f}%"
            )

    print(f"\nCompleted in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
