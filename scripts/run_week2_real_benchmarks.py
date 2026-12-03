"""Week-2 comprehensive evaluation across 5 real MCP/tool-use benchmarks (zero-leakage 3-way splits)."""

from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from calibrate_toolbox.adaptive_scorer import (
    CausalBayesHazardScorer,
    build_pair_feature_tensor,
    compute_clause_matrices,
    compute_server_affinity,
    normalize_row_minmax,
)
from calibrate_toolbox.baselines import (
    AdaptiveKRouter,
    FixedTopKRouter,
    FullContextRouter,
    UncalibratedClosureRouter,
)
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
    propagate_scores,
    propagate_scores_batch,
)
from calibrate_toolbox.graph_builder import (
    build_bidirectional_workflow_graph,
    build_schema_io_graph,
    merge_tool_graphs,
)
from calibrate_toolbox.offline_crc import calibrate_offline_crc
from calibrate_toolbox.online_router import CurveTrackedACIRouter, RouterConfig
from calibrate_toolbox.routers import BM25Router

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "results" / "scores_cache"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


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


def build_corrupted_graph(
    g: ToolGraph,
    drop_frac: float = 0.0,
    spurious_frac: float = 0.0,
    weight: float = 1.0,
    seed: int = 0,
) -> ToolGraph:
    rng = np.random.default_rng(seed)
    n = g.num_tools
    edge_map: Dict[Tuple[int, int], float] = {}
    for u in range(n):
        for v, w in g._adj_out[u]:
            edge_map[(u, v)] = float(w)
    edges = sorted(edge_map.keys())
    if drop_frac > 0.0 and edges:
        keep_n = max(0, int(round((1.0 - drop_frac) * len(edges))))
        keep_idx = rng.choice(len(edges), size=keep_n, replace=False) if keep_n > 0 else np.empty(0, dtype=int)
        edges = [edges[int(i)] for i in keep_idx]
        edge_map = {e: edge_map[e] for e in edges}

    n_spur = int(round(spurious_frac * max(10, len(edges))))
    if n_spur > 0 and n >= 2:
        for _ in range(n_spur * 4):
            if n_spur <= 0:
                break
            u = int(rng.integers(0, n))
            v = int(rng.integers(0, n))
            if u != v and (u, v) not in edge_map:
                edge_map[(u, v)] = float(weight)
                n_spur -= 1

    final_edges = sorted(edge_map.keys())
    final_weights = [edge_map[e] for e in final_edges]
    all_one = all(abs(w - 1.0) < 1e-12 for w in final_weights)
    return ToolGraph(
        num_tools=n,
        edges=final_edges,
        weights=None if all_one else final_weights,
        tool_servers=g.tool_servers,
        tool_tokens=g.tool_tokens,
    )


def equal_miss_fixed_k(
    scores_mat: np.ndarray,
    needed_masks: np.ndarray,
    tool_tokens: np.ndarray,
    target_miss: float,
) -> Tuple[int, float, float]:
    """Smallest integer k on test scores achieving miss <= target_miss."""
    n_q, n_v = scores_mat.shape
    k_req = np.empty(n_q, dtype=np.float64)
    orders = np.argsort(scores_mat, axis=1)[:, ::-1]
    for i in range(n_q):
        inv_r = np.empty(n_v, dtype=np.int64)
        inv_r[orders[i]] = np.arange(1, n_v + 1)
        need = needed_masks[i]
        k_req[i] = float(np.max(inv_r[need])) if np.any(need) else 0.0

    cum_tok = np.cumsum(tool_tokens[orders], axis=1)
    for k in range(1, n_v + 1):
        miss = float(np.mean(k_req > k))
        if miss <= target_miss + 1e-12:
            return k, miss, float(np.mean(cum_tok[:, k - 1]))
    return n_v, 0.0, float(np.sum(tool_tokens))


def load_bundles() -> Dict[str, Dict]:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dense_st = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)

    specs = [
        ("taskbench_pooled", "TaskBench-Pooled", lambda: load_taskbench("pooled"), "bge_large", 0.80, False),
        ("toolhop", "ToolHop", load_toolhop, "bge_large", 0.80, True),
        ("bfcl_multiturn", "BFCL-MultiTurn", load_bfcl_multiturn, "bge_large", 0.65, False),
        ("livemcpbench", "LiveMCPBench", load_livemcpbench, "bge_m3", 0.80, True),
        ("mcpbench", "MCP-Bench", load_mcpbench, "bge_large", 0.75, True),
    ]
    bundles: Dict[str, Dict] = {}
    for slug, title, loader, strong_sfx, k_sup_frac, use_prop_post in specs:
        t0 = time.time()
        ds = loader()
        z = np.load(CACHE_DIR / f"{slug}.npz")
        zs = np.load(CACHE_DIR / f"{slug}_{strong_sfx}.npz")
        sel_idx = z["sel_idx"]
        queries = [ds.queries[int(i)] for i in sel_idx]
        ds_sub = make_sub_dataset(ds, queries)
        needed_masks = np.array([ds_sub.needed_mask(q) for q in queries], dtype=bool)

        raw_small = np.asarray(z["dense"], dtype=np.float64)
        raw_bm25 = np.asarray(z["bm25"], dtype=np.float64)
        raw_cross = np.asarray(z["cross"], dtype=np.float64)
        raw_strong = np.asarray(zs["raw_dense"], dtype=np.float64)
        cl_strong = np.asarray(zs["clause_dense"], dtype=np.float64)

        bm25 = BM25Router(ds.tool_texts)
        mats = compute_clause_matrices(ds_sub, queries, dense_st, bm25, raw_small, raw_bm25)
        srv_strong = compute_server_affinity(cl_strong, ds_sub.tool_servers)
        hyb = (
            0.55 * normalize_row_minmax(cl_strong)
            + 0.15 * normalize_row_minmax(mats["cl_d"])
            + 0.22 * normalize_row_minmax(mats["cl_b"])
            + 0.08 * normalize_row_minmax(srv_strong)
        )
        hyb = np.clip(hyb, 0.0, 1.0)

        g_empty = ToolGraph(
            num_tools=ds_sub.num_tools,
            edges=(),
            tool_servers=ds_sub.tool_servers,
            tool_tokens=ds_sub.tool_tokens,
        )
        g_io = build_schema_io_graph(
            ds_sub,
            dense_model=dense_st,
            top_k_in=2,
            sim_threshold=0.52,
            weighted=True,
            sem_floor=0.45,
            bidirectional_weight=0.75,
        )
        bundles[slug] = {
            "title": title,
            "strong_name": strong_sfx,
            "k_sup_frac": k_sup_frac,
            "use_prop_post": use_prop_post,
            "ds": ds_sub,
            "queries": queries,
            "needed": needed_masks,
            "bm25": raw_bm25,
            "dense_small": raw_small,
            "cross": raw_cross,
            "dense_strong": raw_strong,
            "cl_strong": cl_strong,
            "hyb": hyb,
            "mats": mats,
            "g_empty": g_empty,
            "g_io": g_io,
        }
        print(
            f"Loaded {slug:16s}: V={ds_sub.num_tools:3d}, Q={len(queries):4d}, "
            f"FullTok={int(np.sum(ds_sub.tool_tokens)):6d}, G_io_edges={len(g_io.edges)} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    return bundles


def fit_fold_models(b: Dict, tr_idx: np.ndarray, slug: str, seed: int) -> Tuple[ToolGraph, np.ndarray]:
    """Fit G_bi and CausalBayesHazardScorer strictly inside `tr_idx` (zero cal/test leakage)."""
    ds_sub = b["ds"]
    n_q = len(b["queries"])
    w_flag = slug in ("mcpbench", "bfcl_multiturn")
    g_bi = build_bidirectional_workflow_graph(
        ds_sub,
        tr_idx,
        min_cond_prob=0.22 if w_flag else (0.32 if n_q >= 300 else 0.42),
        max_partners_per_seed=3 if w_flag else 2,
        weighted=w_flag,
    )
    g_use = merge_tool_graphs(g_bi, b["g_io"], scale_factors=[1.0, 0.85])
    s_g = propagate_scores_batch(b["hyb"], g_use)
    X_3d = build_pair_feature_tensor(
        b["mats"], ds_sub, b["queries"], s_g, b["dense_strong"], b["cl_strong"]
    )
    scorer = CausalBayesHazardScorer(seed=seed)
    s_haz = scorer.fit_predict_oof(X_3d, b["needed"], tr_idx, s_g, ds_sub.tool_tokens)
    return g_bi, s_haz


def exp1_offline_validity_real(bundles: Dict[str, Dict]) -> Dict:
    """200 full 3-way splits (20 outer train_graph x 10 (cal, test); 10x10=100 for small datasets)."""
    out = {}
    alphas = [0.05, 0.10, 0.15, 0.20]
    rng = np.random.default_rng(2027)
    graph_labels = [
        "No Graph (G=empty)",
        "Zero-Shot G_io",
        "Bidirectional G_bi",
        "G_bi -40% edges",
        "G_bi +40% spurious (w=0.6)",
    ]

    for slug, b in bundles.items():
        ds_sub = b["ds"]
        n_q = len(b["queries"])
        needed = b["needed"]
        n_tr = max(20, int(0.34 * n_q))
        n_outer = 20 if n_q >= 300 else 10
        n_inner = 10

        res_g: Dict[str, Dict[str, Dict[str, List[float]]]] = {
            gl: {f"{a:.2f}": {"miss": [], "tokens": []} for a in alphas} for gl in graph_labels
        }

        for o_idx in range(n_outer):
            perm_outer = rng.permutation(n_q)
            tr_idx = perm_outer[:n_tr]
            rem_idx = perm_outer[n_tr:]
            n_cal = max(20, int(0.45 * len(rem_idx)))

            g_bi, s_haz = fit_fold_models(b, tr_idx, slug, seed=o_idx)
            graphs_map = {
                "No Graph (G=empty)": b["g_empty"],
                "Zero-Shot G_io": b["g_io"],
                "Bidirectional G_bi": g_bi,
                "G_bi -40% edges": build_corrupted_graph(g_bi, drop_frac=0.40, seed=o_idx),
                "G_bi +40% spurious (w=0.6)": build_corrupted_graph(
                    g_bi, spurious_frac=0.40, weight=0.60, seed=1000 + o_idx
                ),
            }
            props = {gl: propagate_scores_batch(s_haz, g_obj) for gl, g_obj in graphs_map.items()}
            crit_all = {
                gl: np.array([critical_threshold(props[gl][i], needed[i]) for i in range(n_q)])
                for gl in graph_labels
            }

            for i_idx in range(n_inner):
                perm_rem = rng.permutation(rem_idx)
                cal_idx, test_idx = perm_rem[:n_cal], perm_rem[n_cal:]
                for gl in graph_labels:
                    pmat = props[gl]
                    ctaus = crit_all[gl]
                    for a in alphas:
                        tau_hat = calibrate_offline_crc(ctaus[cal_idx], a)
                        ms = (ctaus[test_idx] < tau_hat).astype(np.float64)
                        sel_mat = pmat[test_idx] >= tau_hat
                        toks = sel_mat @ ds_sub.tool_tokens
                        res_g[gl][f"{a:.2f}"]["miss"].append(float(np.mean(ms)))
                        res_g[gl][f"{a:.2f}"]["tokens"].append(float(np.mean(toks)))

        out[slug] = {}
        for gl in graph_labels:
            out[slug][gl] = {}
            for a in alphas:
                ms_arr = np.asarray(res_g[gl][f"{a:.2f}"]["miss"], dtype=np.float64)
                tk_arr = np.asarray(res_g[gl][f"{a:.2f}"]["tokens"], dtype=np.float64)
                out[slug][gl][f"{a:.2f}"] = {
                    "miss_mean": float(np.mean(ms_arr)),
                    "miss_std": float(np.std(ms_arr)),
                    "miss_q10": float(np.quantile(ms_arr, 0.10)),
                    "miss_q90": float(np.quantile(ms_arr, 0.90)),
                    "tokens_mean": float(np.mean(tk_arr)),
                    "n_splits": int(len(ms_arr)),
                    "miss_dist": ms_arr.tolist(),
                }
        gbi_10 = out[slug]["Bidirectional G_bi"]["0.10"]
        spur_10 = out[slug]["G_bi +40% spurious (w=0.6)"]["0.10"]
        print(
            f"[Exp1 Validity] {slug:16s} (n_splits={gbi_10['n_splits']}): "
            f"G_bi@0.10 miss={gbi_10['miss_mean']:.4f}+/-{gbi_10['miss_std']:.3f} "
            f"(tok={gbi_10['tokens_mean']:.0f}), +40%Spur miss={spur_10['miss_mean']:.4f}",
            flush=True,
        )
    return out


def exp2_pareto_real(bundles: Dict[str, Dict]) -> Dict:
    """Offline + Online Mode A & Mode B Pareto vs equal-miss Fixed-k across all 5 benchmarks."""
    out = {}
    alphas = [0.05, 0.10, 0.15, 0.20]
    k_grid = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 75, 100, 140, 200, 280, 380, 480]
    rng = np.random.default_rng(777)

    for slug, b in bundles.items():
        ds_sub = b["ds"]
        needed = b["needed"]
        n_q = len(b["queries"])
        n_tools = ds_sub.num_tools
        k_sup = max(50, int(b["k_sup_frac"] * n_tools))
        n_tr = max(20, int(0.34 * n_q))
        n_cal = max(20, int(0.30 * n_q))
        n_splits = 10
        use_prop_post = b["use_prop_post"]
        p_audit = 0.06

        res_bench: Dict[str, object] = {
            "full_tokens": float(np.sum(ds_sub.tool_tokens)),
            "k_sup": int(k_sup),
            "ref_sufficiency": {},
            "baselines": {"raw_strong": {}, "hybrid": {}, "misc": {}},
            "offline": {},
            "online": {},
            "equal_miss_summary_010": {},
        }

        # Reference sufficiency check
        for k_chk in (20, 50, 100, k_sup):
            kk = min(k_chk, n_tools)
            r_raw, r_hyb, r_gio = [], [], []
            for i in range(n_q):
                idx_r = np.argpartition(b["dense_strong"][i], -kk)[-kk:]
                m_r = np.zeros(n_tools, dtype=bool); m_r[idx_r] = True
                r_raw.append(float(np.all(m_r[needed[i]])))

                idx_h = np.argpartition(b["hyb"][i], -kk)[-kk:]
                m_h = np.zeros(n_tools, dtype=bool); m_h[idx_h] = True
                r_hyb.append(float(np.all(m_h[needed[i]])))
                m_g = b["g_io"].ancestors(idx_h)
                r_gio.append(float(np.all(m_g[needed[i]])))
            res_bench["ref_sufficiency"][f"top{k_chk}"] = {
                "raw_strong_recall": float(np.mean(r_raw)),
                "hyb_recall": float(np.mean(r_hyb)),
                "hyb_gio_recall": float(np.mean(r_gio)),
            }

        # Static baselines on full evaluation queries
        def eval_static(router_obj, mat, g_obj):
            ms, ts = [], []
            for i in range(n_q):
                mask = router_obj.select(mat[i], g_obj)
                ms.append(0.0 if np.all(mask[needed[i]]) else 1.0)
                ts.append(float(np.sum(ds_sub.tool_tokens[mask])))
            return {"miss_rate": float(np.mean(ms)), "net_tokens": float(np.mean(ts))}

        res_bench["baselines"]["misc"]["Full Context"] = eval_static(
            FullContextRouter(), b["dense_strong"], b["g_empty"]
        )
        for k in k_grid:
            if k >= n_tools:
                continue
            res_bench["baselines"]["raw_strong"][str(k)] = eval_static(
                FixedTopKRouter(k, use_closure=False), b["dense_strong"], b["g_empty"]
            )
            res_bench["baselines"]["hybrid"][str(k)] = eval_static(
                FixedTopKRouter(k, use_closure=False), b["hyb"], b["g_empty"]
            )
        res_bench["baselines"]["misc"]["Top-20 + G_io"] = eval_static(
            UncalibratedClosureRouter(top_k=min(20, n_tools)), b["hyb"], b["g_io"]
        )
        res_bench["baselines"]["misc"]["Adaptive-k"] = eval_static(
            AdaptiveKRouter(k_min=2, k_max=min(60, n_tools - 1), buffer=2, use_closure=False),
            b["hyb"],
            b["g_empty"],
        )
        res_bench["baselines"]["misc"]["Adaptive-k + G_io"] = eval_static(
            AdaptiveKRouter(k_min=2, k_max=min(60, n_tools - 1), buffer=2, use_closure=True),
            b["hyb"],
            b["g_io"],
        )

        # Precompute n_splits outer models once
        folds = []
        for sp in range(n_splits):
            perm = rng.permutation(n_q)
            tr, cal, te = perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :]
            g_bi, s_haz = fit_fold_models(b, tr, slug, seed=sp)
            folds.append((tr, cal, te, g_bi, s_haz))

        # Offline CRC: Ours (BayesHaz + G_bi) vs Conformal No-Closure
        for off_name, apply_g in [
            ("Ours Offline (BayesHaz + G_bi)", use_prop_post),
            ("Conformal No-Closure", False),
        ]:
            res_bench["offline"][off_name] = {}
            for a in alphas:
                ms_l, tk_l, fth_l, ftr_l, kh_l, kr_l = [], [], [], [], [], []
                for sp, (tr, cal, te, g_bi, s_haz) in enumerate(folds):
                    mat = propagate_scores_batch(s_haz, g_bi) if apply_g else s_haz
                    taus = np.array([critical_threshold(mat[i], needed[i]) for i in cal])
                    tau_hat = calibrate_offline_crc(taus, a)
                    ms = np.array([0.0 if np.all(candidate_set(mat[i], tau_hat)[needed[i]]) else 1.0 for i in te])
                    tks = np.array([float(np.sum(ds_sub.tool_tokens[candidate_set(mat[i], tau_hat)])) for i in te])
                    mm, mt = float(np.mean(ms)), float(np.mean(tks))
                    kh, _, fth = equal_miss_fixed_k(b["hyb"][te], needed[te], ds_sub.tool_tokens, mm)
                    kr, _, ftr = equal_miss_fixed_k(b["dense_strong"][te], needed[te], ds_sub.tool_tokens, mm)
                    ms_l.append(mm); tk_l.append(mt)
                    fth_l.append(fth); ftr_l.append(ftr); kh_l.append(kh); kr_l.append(kr)
                mm_a, mt_a = float(np.mean(ms_l)), float(np.mean(tk_l))
                fth_a, ftr_a = float(np.mean(fth_l)), float(np.mean(ftr_l))
                res_bench["offline"][off_name][f"{a:.2f}"] = {
                    "miss_rate": mm_a,
                    "net_tokens": mt_a,
                    "eq_fix_hyb_tok": fth_a,
                    "eq_fix_raw_tok": ftr_a,
                    "sav_vs_fix_hyb_pct": float(100.0 * (1.0 - mt_a / max(1e-9, fth_a))),
                    "sav_vs_fix_raw_pct": float(100.0 * (1.0 - mt_a / max(1e-9, ftr_a))),
                }

        # Online methods across alphas
        online_specs = {
            "Pointwise IPW-ACI": dict(mode="mode_a", use_curve=False),
            "Ours Online Mode A": dict(mode="mode_a", use_curve=True),
            "Ours Online Mode B": dict(mode="mode_b", use_curve=True),
        }
        for on_name, spec in online_specs.items():
            res_bench["online"][on_name] = {}
            for a in alphas:
                ms_l, rms_l, sel_l, amt_l, fth_l, ftr_l = [], [], [], [], [], []
                for sp, (tr, cal, te, g_bi, s_haz) in enumerate(folds):
                    stream = np.concatenate([cal, te])
                    if len(stream) < 350:
                        stream = np.tile(stream, 5)
                    n_half = len(stream) // 2
                    cfg = RouterConfig(
                        alpha=a,
                        eta=0.003 if spec["use_curve"] else 0.008,
                        p_min=p_audit,
                        mode=spec["mode"],
                        use_curve_tracker=spec["use_curve"],
                        use_control_variate=True,
                        use_closure=use_prop_post,
                        curve_decay=0.9993,
                        tau_init=0.45,
                        curve_min_eff_audits=2.0,
                        k_sup=k_sup,
                        enable_drift_trigger=False,
                        escalate_on_miss_signal=False,
                    )
                    router = CurveTrackedACIRouter(cfg, seed=100 + sp)
                    ms, rs, sels, ams, ev_idx = [], [], [], [], []
                    for st_i, qi in enumerate(stream):
                        sr = router.step(s_haz[int(qi)], g_bi, needed[int(qi)])
                        if st_i >= n_half:
                            ms.append(sr.true_loss)
                            if sr.audited:
                                rs.append(sr.ref_miss)
                            sels.append(sr.selected_tokens)
                            ams.append(sr.amortized_tokens)
                            ev_idx.append(int(qi))
                    mm, mt, amt = float(np.mean(ms)), float(np.mean(sels)), float(np.mean(ams))
                    ea = np.asarray(ev_idx, dtype=np.int64)
                    _, _, fth = equal_miss_fixed_k(b["hyb"][ea], needed[ea], ds_sub.tool_tokens, mm)
                    _, _, ftr = equal_miss_fixed_k(b["dense_strong"][ea], needed[ea], ds_sub.tool_tokens, mm)
                    ms_l.append(mm); rms_l.append(float(np.mean(rs)) if rs else 0.0)
                    sel_l.append(mt); amt_l.append(amt); fth_l.append(fth); ftr_l.append(ftr)
                mm_a, amt_a = float(np.mean(ms_l)), float(np.mean(amt_l))
                fth_a, ftr_a = float(np.mean(fth_l)), float(np.mean(ftr_l))
                res_bench["online"][on_name][f"{a:.2f}"] = {
                    "miss_rate": mm_a,
                    "ref_miss": float(np.mean(rms_l)),
                    "selected_tokens": float(np.mean(sel_l)),
                    "net_tokens": amt_a,
                    "eq_fix_hyb_tok": fth_a,
                    "eq_fix_raw_tok": ftr_a,
                    "sav_vs_fix_hyb_pct": float(100.0 * (1.0 - amt_a / max(1e-9, fth_a))),
                    "sav_vs_fix_raw_pct": float(100.0 * (1.0 - amt_a / max(1e-9, ftr_a))),
                }

        off_010 = res_bench["offline"]["Ours Offline (BayesHaz + G_bi)"]["0.10"]
        on_010 = res_bench["online"]["Ours Online Mode A"]["0.10"]
        res_bench["equal_miss_summary_010"] = {
            "offline": off_010,
            "online_mode_a": on_010,
        }
        print(
            f"[Exp2 Pareto]  {slug:16s} @0.10 | Offline: miss={off_010['miss_rate']:.3f}, "
            f"tok={off_010['net_tokens']:.0f}, sav_Hyb={off_010['sav_vs_fix_hyb_pct']:+.1f}%, "
            f"sav_Raw={off_010['sav_vs_fix_raw_pct']:+.1f}% | "
            f"OnlineA(p=0.06): miss={on_010['miss_rate']:.3f}, amort={on_010['net_tokens']:.0f}, "
            f"sav_Hyb={on_010['sav_vs_fix_hyb_pct']:+.1f}%, sav_Raw={on_010['sav_vs_fix_raw_pct']:+.1f}%",
            flush=True,
        )
        out[slug] = res_bench
    return out


def exp2b_audit_economics_real(bundles: Dict[str, Dict]) -> Dict:
    """Sweep p_min in {0.03, 0.05, 0.07, 0.10, 0.15, 0.25} on TaskBench-Pooled and BFCL-MultiTurn."""
    out = {}
    p_grid = [0.03, 0.05, 0.07, 0.10, 0.15, 0.25]
    alpha = 0.10
    rng = np.random.default_rng(909)

    for slug in ["taskbench_pooled", "bfcl_multiturn"]:
        b = bundles[slug]
        ds_sub = b["ds"]
        needed = b["needed"]
        n_q = len(b["queries"])
        k_sup = max(50, int(b["k_sup_frac"] * ds_sub.num_tools))
        n_tr = int(0.34 * n_q)
        n_cal = int(0.30 * n_q)
        use_prop = b["use_prop_post"]

        folds = []
        for sp in range(6):
            perm = rng.permutation(n_q)
            tr, cal, te = perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :]
            g_bi, s_haz = fit_fold_models(b, tr, slug, seed=sp)
            folds.append((cal, te, g_bi, s_haz))

        out[slug] = {}
        for p_val in p_grid:
            ms_l, sel_l, amt_l, ftr_l = [], [], [], []
            for sp, (cal, te, g_bi, s_haz) in enumerate(folds):
                stream = np.concatenate([cal, te])
                nh = len(stream) // 2
                cfg = RouterConfig(
                    alpha=alpha,
                    eta=max(0.002, min(0.012, 0.05 * p_val)),
                    p_min=p_val,
                    mode="mode_a",
                    use_curve_tracker=True,
                    use_control_variate=True,
                    use_closure=use_prop,
                    curve_decay=0.9993,
                    tau_init=0.45,
                    curve_min_eff_audits=2.0,
                    k_sup=k_sup,
                    enable_drift_trigger=False,
                    escalate_on_miss_signal=False,
                )
                router = CurveTrackedACIRouter(cfg, seed=500 + sp)
                ms, sels, ams, ev_idx = [], [], [], []
                for st_i, qi in enumerate(stream):
                    sr = router.step(s_haz[int(qi)], g_bi, needed[int(qi)])
                    if st_i >= nh:
                        ms.append(sr.true_loss)
                        sels.append(sr.selected_tokens)
                        ams.append(sr.amortized_tokens)
                        ev_idx.append(int(qi))
                mm, mt, amt = float(np.mean(ms)), float(np.mean(sels)), float(np.mean(ams))
                ea = np.asarray(ev_idx, dtype=np.int64)
                _, _, ftr = equal_miss_fixed_k(b["dense_strong"][ea], needed[ea], ds_sub.tool_tokens, mm)
                ms_l.append(mm); sel_l.append(mt); amt_l.append(amt); ftr_l.append(ftr)
            amt_m, ftr_m = float(np.mean(amt_l)), float(np.mean(ftr_l))
            out[slug][f"{p_val:.2f}"] = {
                "miss_rate": float(np.mean(ms_l)),
                "overshoot": float(max(0.0, float(np.mean(ms_l)) - alpha)),
                "selected_tokens": float(np.mean(sel_l)),
                "net_tokens": amt_m,
                "audit_overhead_tok": float(amt_m - float(np.mean(sel_l))),
                "sav_vs_fix_raw_pct": float(100.0 * (1.0 - amt_m / max(1e-9, ftr_m))),
            }
        print(
            f"[Exp2b AuditEcon] {slug:16s} | p=0.05 sav={out[slug]['0.05']['sav_vs_fix_raw_pct']:+.1f}% "
            f"| p=0.10 sav={out[slug]['0.10']['sav_vs_fix_raw_pct']:+.1f}% "
            f"| p=0.25 sav={out[slug]['0.25']['sav_vs_fix_raw_pct']:+.1f}%",
            flush=True,
        )
    return out


def exp3_router_quality_ablation(bundles: Dict[str, Dict]) -> Dict:
    """Compare BM25 -> Dense Small -> Strong Dense -> Clause-Hybrid -> BayesHaz + G_bi @ alpha=0.10."""
    out = {}
    alpha = 0.10
    rng = np.random.default_rng(11)

    for slug, b in bundles.items():
        ds_sub = b["ds"]
        needed = b["needed"]
        n_q = len(b["queries"])
        k_sup = max(50, int(b["k_sup_frac"] * ds_sub.num_tools))
        n_tr = max(20, int(0.34 * n_q))
        n_cal = max(20, int(0.30 * n_q))
        out[slug] = {}

        folds = []
        for sp in range(5):
            perm = rng.permutation(n_q)
            tr, cal, te = perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :]
            g_bi, s_haz = fit_fold_models(b, tr, slug, seed=sp)
            folds.append((cal, te, g_bi, s_haz))

        tiers = [
            ("bm25", lambda sp: (b["bm25"], b["g_io"], True)),
            ("dense_small", lambda sp: (b["dense_small"], b["g_io"], True)),
            ("dense_strong", lambda sp: (b["dense_strong"], b["g_io"], True)),
            ("clause_hybrid", lambda sp: (b["hyb"], folds[sp][2], True)),
            ("bayes_haz_gbi", lambda sp: (folds[sp][3], folds[sp][2], b["use_prop_post"])),
        ]
        for rname, get_mat in tiers:
            ms_l, amt_l, ref_l = [], [], []
            for sp, (cal, te, g_bi, s_haz) in enumerate(folds):
                s_mat, g_use, use_cl = get_mat(sp)
                stream = np.concatenate([cal, te])
                if len(stream) < 350:
                    stream = np.tile(stream, 5)
                nh = len(stream) // 2
                cfg = RouterConfig(
                    alpha=alpha,
                    eta=0.004,
                    p_min=0.06,
                    mode="mode_a",
                    use_curve_tracker=True,
                    use_control_variate=True,
                    use_closure=use_cl,
                    curve_decay=0.9993,
                    tau_init=0.50,
                    curve_min_eff_audits=2.0,
                    k_sup=k_sup,
                )
                router = CurveTrackedACIRouter(cfg, seed=sp)
                ms, ams, rs = [], [], []
                for st_i, qi in enumerate(stream):
                    sr = router.step(s_mat[int(qi)], g_use, needed[int(qi)])
                    if st_i >= nh:
                        ms.append(sr.true_loss)
                        ams.append(sr.amortized_tokens)
                        if sr.audited:
                            rs.append(sr.ref_miss)
                ms_l.append(float(np.mean(ms)))
                amt_l.append(float(np.mean(ams)))
                ref_l.append(float(np.mean(rs)) if rs else 0.0)
            out[slug][rname] = {
                "miss_rate": float(np.mean(ms_l)),
                "net_tokens": float(np.mean(amt_l)),
                "ref_gap": float(np.mean(ref_l)),
            }
        print(
            f"[Exp3 Routers] {slug:16s} | small={out[slug]['dense_small']['net_tokens']:.0f} "
            f"-> strong={out[slug]['dense_strong']['net_tokens']:.0f} "
            f"-> hyb={out[slug]['clause_hybrid']['net_tokens']:.0f} "
            f"-> BayesHaz={out[slug]['bayes_haz_gbi']['net_tokens']:.0f}",
            flush=True,
        )
    return out


def exp4_real_mcp_drift(bundles: Dict[str, Dict]) -> Dict:
    """Real-data MCP-Drift on TaskBench-Pooled with BayesHaz+G_bi pre-warmed init and schema shocks."""
    tb = bundles["taskbench_pooled"]
    ds_tb = tb["ds"]
    qs_tb = tb["queries"]
    needed_tb = tb["needed"]
    n_q = len(qs_tb)

    T = 2000
    n_seeds = 8
    alpha = 0.10
    win = 120
    methods = [
        "Fixed Offline CRC",
        "Pointwise IPW-ACI",
        "Curve-Tracked (No Trigger)",
        "Ours (Curve + Hash Trigger)",
    ]
    traces = {m: np.zeros((n_seeds, T)) for m in methods}
    aud_rates = {m: [] for m in methods}
    tok_means = {m: [] for m in methods}

    for s_idx in range(n_seeds):
        rng = np.random.default_rng(800 + s_idx)
        perm = rng.permutation(n_q)
        tr_idx, cal_idx, eval_pool = perm[:450], perm[450:750], perm[750:]

        g_cal, s_haz = fit_fold_models(tb, tr_idx, "taskbench_pooled", seed=s_idx)
        cal_taus = np.array([critical_threshold(s_haz[i], needed_tb[i]) for i in cal_idx])
        tau_fixed = calibrate_offline_crc(cal_taus, alpha)

        idx_dom = {
            d_id: [int(i) for i in eval_pool if qs_tb[int(i)].primary_server == d_id]
            for d_id in (0, 1, 2)
        }

        stream_s, stream_n, stream_hashes = [], [], []
        hashes = {0: "v1_0", 1: "v1_1", 2: "v1_2"}
        for t in range(T):
            if t == 500:
                hashes[1] = "v2_1_para"
                hashes[2] = "v2_2_para"
            elif t == 1000:
                hashes[0] = "v2_0_dup"

            if t < 1500:
                dom = int(rng.choice([0, 1, 2], p=[0.4, 0.3, 0.3]))
            else:
                dom = int(rng.choice([0, 1, 2], p=[0.05, 0.45, 0.50]))
            qi = int(rng.choice(idx_dom[dom]))
            sc = s_haz[qi].copy()
            nd = needed_tb[qi]

            if t >= 500 and dom in (1, 2):
                # Description paraphrase shifts target tools down by ~0.30 logit-hazard score
                sc[nd] = np.clip(sc[nd] - 0.30, 0.0, 1.0)
            if t >= 1000:
                # Confusable distractors on server 0 inflate distractors above threshold
                srv0_idx = np.where(ds_tb.tool_servers == 0)[0][:8]
                sc[srv0_idx] = np.clip(sc[srv0_idx] + 0.35, 0.0, 0.99)

            stream_s.append(sc)
            stream_n.append(nd)
            stream_hashes.append(dict(hashes))

        for m_name in methods:
            if m_name == "Fixed Offline CRC":
                tks = []
                for t in range(T):
                    sel = candidate_set(stream_s[t], tau_fixed)
                    traces[m_name][s_idx, t] = 0.0 if np.all(sel[stream_n[t]]) else 1.0
                    tks.append(float(np.sum(ds_tb.tool_tokens[sel])))
                aud_rates[m_name].append(0.0)
                tok_means[m_name].append(float(np.mean(tks)))
            else:
                cfg = RouterConfig(
                    alpha=alpha,
                    eta=0.005 if "Pointwise" not in m_name else 0.015,
                    p_min=0.06,
                    mode="mode_a",
                    use_curve_tracker=("Pointwise" not in m_name),
                    use_control_variate=True,
                    use_closure=False,
                    enable_drift_trigger=("Hash Trigger" in m_name),
                    drift_p_burst=0.50,
                    drift_decay=0.88,
                    curve_decay=0.9990,
                    tau_init=tau_fixed,
                    curve_min_eff_audits=2.0,
                    k_sup=82,
                )
                router = CurveTrackedACIRouter(cfg, seed=s_idx)
                n_aud = 0
                tks = []
                for t in range(T):
                    router.notify_server_schemas(stream_hashes[t])
                    res = router.step(stream_s[t], g_cal, stream_n[t])
                    traces[m_name][s_idx, t] = res.true_loss
                    tks.append(res.amortized_tokens)
                    if res.audited:
                        n_aud += 1
                aud_rates[m_name].append(n_aud / T)
                tok_means[m_name].append(float(np.mean(tks)))

    kernel = np.ones(win) / win
    out = {"window": win, "methods": {}}
    for m_name, mat in traces.items():
        mean_curve = np.mean(mat, axis=0)
        rolled = np.convolve(mean_curve, kernel, mode="valid")
        out["methods"][m_name] = {
            "rolled": rolled.tolist(),
            "overall_miss": float(np.mean(mean_curve)),
            "pre_shock_miss": float(np.mean(mean_curve[:500])),
            "post_shocks": [
                float(np.mean(mean_curve[500:650])),
                float(np.mean(mean_curve[1000:1150])),
                float(np.mean(mean_curve[1500:1650])),
            ],
            "audit_rate": float(np.mean(aud_rates[m_name])),
            "net_tokens": float(np.mean(tok_means[m_name])),
        }
        r = out["methods"][m_name]
        print(
            f"[Exp4 Drift]   {m_name:26s} | overall={r['overall_miss']:.3f}, "
            f"shocks={[round(x, 3) for x in r['post_shocks']]}, aud={r['audit_rate']:.3f}, tok={r['net_tokens']:.0f}",
            flush=True,
        )
    return out


def exp5_real_mondrian(bundles: Dict[str, Dict]) -> Dict:
    """Measure per-server worst/tail miss parity on TaskBench, BFCL-MultiTurn, and MCP-Bench."""
    out = {}
    alpha = 0.10
    rng = np.random.default_rng(404)

    for slug in ["bfcl_multiturn", "taskbench_pooled", "mcpbench"]:
        b = bundles[slug]
        ds_sub = b["ds"]
        needed = b["needed"]
        n_q = len(b["queries"])
        k_sup = max(50, int(b["k_sup_frac"] * ds_sub.num_tools))
        n_tr = max(20, int(0.34 * n_q))
        n_cal = max(20, int(0.30 * n_q))
        p_audit = 0.08
        use_prop = b["use_prop_post"]
        out[slug] = {}

        folds = []
        for sp in range(8):
            perm = rng.permutation(n_q)
            tr, cal, te = perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :]
            g_bi, s_haz = fit_fold_models(b, tr, slug, seed=sp)
            folds.append((cal, te, g_bi, s_haz))

        for use_m in (False, True):
            label = "Hierarchical Mondrian" if use_m else "Global Only"
            marg_l, worst_l, std_srv_l, tok_l = [], [], [], []
            for sp, (cal, te, g_bi, s_haz) in enumerate(folds):
                stream = np.concatenate([cal, te])
                if len(stream) < 350:
                    stream = np.tile(stream, 5)
                nh = len(stream) // 2
                cfg = RouterConfig(
                    alpha=alpha,
                    eta=0.004,
                    p_min=p_audit,
                    mode="mode_a",
                    use_closure=use_prop,
                    use_mondrian_servers=use_m,
                    mondrian_eta=0.025,
                    mondrian_prior=12.0,
                    mondrian_max_shift=0.20,
                    curve_decay=0.9993,
                    tau_init=0.45,
                    curve_min_eff_audits=2.0,
                    k_sup=k_sup,
                )
                router = CurveTrackedACIRouter(cfg, seed=sp)
                srv_losses: Dict[int, List[float]] = {}
                ms, ts = [], []
                for st_i, qi in enumerate(stream):
                    q_obj = b["queries"][int(qi)]
                    sr = router.step(s_haz[int(qi)], g_bi, needed[int(qi)])
                    if st_i >= nh:
                        ms.append(sr.true_loss)
                        ts.append(sr.amortized_tokens)
                        srv_losses.setdefault(q_obj.primary_server, []).append(sr.true_loss)
                marg_l.append(float(np.mean(ms)))
                tok_l.append(float(np.mean(ts)))
                per_srv = [float(np.mean(v)) for v in srv_losses.values() if len(v) >= 5]
                if per_srv:
                    worst_l.append(float(np.max(per_srv)))
                    std_srv_l.append(float(np.std(per_srv)))
            out[slug][label] = {
                "marginal_miss": float(np.mean(marg_l)),
                "worst_server_miss": float(np.mean(worst_l)) if worst_l else 0.0,
                "server_miss_std": float(np.mean(std_srv_l)) if std_srv_l else 0.0,
                "net_tokens": float(np.mean(tok_l)),
            }
        g_o = out[slug]["Global Only"]
        h_m = out[slug]["Hierarchical Mondrian"]
        print(
            f"[Exp5 Mondrian] {slug:16s} | Global worst={g_o['worst_server_miss']:.3f} -> "
            f"Mondrian worst={h_m['worst_server_miss']:.3f} (marg={h_m['marginal_miss']:.3f}, tok={h_m['net_tokens']:.0f})",
            flush=True,
        )
    return out


def make_week2_figures(exp1: Dict, exp2: Dict, exp2b: Dict, exp3: Dict, exp4: Dict, exp5: Dict) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 5: Pareto Frontier across 4 key benchmarks
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))
    show = [
        ("taskbench_pooled", "TaskBench-Pooled (103 tools, 3 domains)"),
        ("bfcl_multiturn", "BFCL-MultiTurn (153 tools, 12 servers)"),
        ("mcpbench", "MCP-Bench (298 tools, 28 servers)"),
        ("toolhop", "ToolHop (622 tools, multi-hop chains)"),
    ]
    for ax, (slug, title) in zip(axes.flat, show):
        rb = exp2[slug]
        full_tok = rb["full_tokens"]

        def plot_curve(d_map, **kw):
            pts = sorted([(float(k), v["miss_rate"], v["net_tokens"] / full_tok) for k, v in d_map.items()])
            ax.plot([p[1] for p in pts], [p[2] for p in pts], **kw)

        plot_curve(rb["baselines"]["raw_strong"], color="#7f8c8d", ls="--", marker="o", ms=3.8, label="Fixed-k (Strong Dense)")
        plot_curve(rb["baselines"]["hybrid"], color="#2980b9", ls="-.", marker="^", ms=4.0, label="Fixed-k (Clause-Hyb)")
        ak = rb["baselines"]["misc"]["Adaptive-k"]
        ax.scatter([ak["miss_rate"]], [ak["net_tokens"] / full_tok], color="#8e44ad", marker="D", s=55, label="Adaptive-k")

        plot_curve(rb["online"]["Pointwise IPW-ACI"], color="#e67e22", ls=":", marker="v", ms=5.0, label="Pointwise IPW-ACI")
        plot_curve(rb["offline"]["Ours Offline (BayesHaz + G_bi)"], color="#16a085", ls="-", lw=2.0, marker="s", ms=5.5, label="Ours Offline (BayesHaz+G_bi)")
        plot_curve(rb["online"]["Ours Online Mode A"], color="#c0392b", ls="-", lw=2.3, marker="*", ms=8.5, label="Ours Online Mode A (p=0.06, net)")

        ax.axvline(0.10, color="#2c3e50", ls=":", lw=1.0, alpha=0.6)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Chain Miss Rate (lower is better)")
        ax.set_ylabel("Tokens / Full Context (incl. audit cost)")
        ax.set_xlim(-0.01, 0.35)
        ax.set_ylim(0.0, 1.05)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Pareto Frontier on Real Multi-Tool Benchmarks (3-Way Zero-Leakage Splits)", y=1.03, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(RESULTS_DIR / "fig5_real_pareto_validity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: (a) 200-split Validity & Graph-Invariance, (b) Router Tiers, (c) Real MCP-Drift, (d) Mondrian + Audit Econ
    fig2, axes2 = plt.subplots(2, 2, figsize=(12.6, 8.8))

    # (a) 200-split empirical miss rate at alpha=0.10 across graph variants
    ax = axes2[0, 0]
    bench_order = ["taskbench_pooled", "bfcl_multiturn", "toolhop", "mcpbench", "livemcpbench"]
    g_variants = ["No Graph (G=empty)", "Zero-Shot G_io", "Bidirectional G_bi", "G_bi +40% spurious (w=0.6)"]
    g_cols = ["#95a5a6", "#3498db", "#27ae60", "#e67e22"]
    x = np.arange(len(bench_order))
    bw = 0.19
    for gi, (gl, col) in enumerate(zip(g_variants, g_cols)):
        means = [exp1[s][gl]["0.10"]["miss_mean"] for s in bench_order]
        stds = [exp1[s][gl]["0.10"]["miss_std"] for s in bench_order]
        ax.bar(x + (gi - 1.5) * bw, means, bw, yerr=stds, capsize=2.5, color=col, alpha=0.9, label=gl)
    ax.axhline(0.10, color="#c0392b", ls="--", lw=1.4, label="Target alpha = 0.10")
    ax.set_xticks(x)
    ax.set_xticklabels(["TaskBench", "BFCL", "ToolHop", "MCP-Bench", "LiveMCP"])
    ax.set_ylabel("Test Miss Rate (200 / 100 3-way splits)")
    ax.set_title("(a) Finite-Sample Validity & Graph-Invariance (Prop. 1)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")

    # (b) Router Tier Progression (% Full Context Tokens at alpha=0.10)
    ax = axes2[0, 1]
    tier_keys = ["bm25", "dense_small", "dense_strong", "clause_hybrid", "bayes_haz_gbi"]
    tier_labels = ["BM25", "BGE-small", "Strong Dense", "Clause-Hyb", "BayesHaz+G_bi"]
    tier_cols = ["#95a5a6", "#7f8c8d", "#3498db", "#9b59b6", "#c0392b"]
    tw = 0.15
    for ti, (tk, tl, col) in enumerate(zip(tier_keys, tier_labels, tier_cols)):
        vals = [exp3[s][tk]["net_tokens"] / exp2[s]["full_tokens"] for s in bench_order]
        ax.bar(x + (ti - 2.0) * tw, vals, tw, color=col, label=tl)
    ax.set_xticks(x)
    ax.set_xticklabels(["TaskBench", "BFCL", "ToolHop", "MCP-Bench", "LiveMCP"])
    ax.set_ylabel("Amortized Tokens / Full Context (p=0.06)")
    ax.set_title("(b) Retrieval Quality & BayesHaz Tier Ablation (alpha=0.10)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left")

    # (c) Real MCP-Drift Trace
    ax = axes2[1, 0]
    w = exp4["window"]
    t_axis = np.arange(w - 1, 2000)
    drift_styles = [
        ("Fixed Offline CRC", "#7f8c8d", "--"),
        ("Pointwise IPW-ACI", "#e67e22", ":"),
        ("Curve-Tracked (No Trigger)", "#2980b9", "-."),
        ("Ours (Curve + Hash Trigger)", "#c0392b", "-"),
    ]
    for m_name, col, ls in drift_styles:
        ax.plot(t_axis, exp4["methods"][m_name]["rolled"], color=col, ls=ls, lw=1.8, label=m_name)
    ax.axhline(0.10, color="#2c3e50", ls=":", lw=1.0)
    for xv in (500, 1000, 1500):
        ax.axvline(xv, color="#34495e", ls="--", lw=0.9, alpha=0.55)
    ax.set_title("(c) Real-Data MCP-Drift (TaskBench-Pooled + BayesHaz)", fontweight="bold")
    ax.set_xlabel("Online Round t (shocks at 500, 1000, 1500)")
    ax.set_ylabel(f"{w}-Step Rolling Miss Rate")
    ax.legend(fontsize=7.5, loc="upper left")

    # (d) Hierarchical Mondrian Worst-Server Parity
    ax = axes2[1, 1]
    m_benches = ["bfcl_multiturn", "taskbench_pooled", "mcpbench"]
    mx = np.arange(len(m_benches))
    g_worst = [exp5[s]["Global Only"]["worst_server_miss"] for s in m_benches]
    h_worst = [exp5[s]["Hierarchical Mondrian"]["worst_server_miss"] for s in m_benches]
    g_marg = [exp5[s]["Global Only"]["marginal_miss"] for s in m_benches]
    h_marg = [exp5[s]["Hierarchical Mondrian"]["marginal_miss"] for s in m_benches]
    ax.bar(mx - 0.18, g_worst, 0.34, color="#95a5a6", label="Global Worst-Server Miss")
    ax.bar(mx + 0.18, h_worst, 0.34, color="#16a085", label="Mondrian Worst-Server Miss")
    ax.scatter(mx - 0.18, g_marg, color="#2c3e50", marker="o", zorder=5, label="Global Marginal Miss")
    ax.scatter(mx + 0.18, h_marg, color="#c0392b", marker="*", s=80, zorder=5, label="Mondrian Marginal Miss")
    ax.axhline(0.10, color="#c0392b", ls="--", lw=1.1)
    ax.set_xticks(mx)
    ax.set_xticklabels(["BFCL (12 srvs)", "TaskBench (3 dom)", "MCP-Bench (28 srvs)"])
    ax.set_ylabel("Miss Rate (worst server & marginal)")
    ax.set_title("(d) Per-Server Parity via Hierarchical Mondrian (Upgr. #6)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left")

    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / "fig6_real_drift_and_routers.png", dpi=180, bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    t0 = time.time()
    bundles = load_bundles()
    print("\n--- Running Exp 1 (200 / 100 Full 3-Way Zero-Leakage Splits) ---", flush=True)
    exp1 = exp1_offline_validity_real(bundles)
    print("\n--- Running Exp 2 (Pareto & Amortized Savings vs Equal-Miss Fixed-k) ---", flush=True)
    exp2 = exp2_pareto_real(bundles)
    print("\n--- Running Exp 2b (Audit Economics Sweep p in [0.03, 0.25]) ---", flush=True)
    exp2b = exp2b_audit_economics_real(bundles)
    print("\n--- Running Exp 3 (Router Tier Ablation) ---", flush=True)
    exp3 = exp3_router_quality_ablation(bundles)
    print("\n--- Running Exp 4 (Real-Data MCP-Drift) ---", flush=True)
    exp4 = exp4_real_mcp_drift(bundles)
    print("\n--- Running Exp 5 (Hierarchical Mondrian Multi-Server Parity) ---", flush=True)
    exp5 = exp5_real_mondrian(bundles)

    make_week2_figures(exp1, exp2, exp2b, exp3, exp4, exp5)

    # Compact summary JSON (drop raw 200-element miss_dist arrays into separate field or keep compact)
    summary = {
        "exp1_validity": {
            slug: {
                gl: {
                    ak: {k: v for k, v in av.items() if k != "miss_dist"}
                    for ak, av in gv.items()
                }
                for gl, gv in sv.items()
            }
            for slug, sv in exp1.items()
        },
        "exp2_pareto": exp2,
        "exp2b_audit_economics": exp2b,
        "exp3_router_tiers": exp3,
        "exp4_mcp_drift": {
            "window": exp4["window"],
            "methods": {
                k: {kk: vv for kk, vv in v.items() if kk != "rolled"}
                for k, v in exp4["methods"].items()
            },
        },
        "exp5_mondrian": exp5,
        "elapsed_sec": float(time.time() - t0),
    }
    (RESULTS_DIR / "week2_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWeek-2 full benchmark suite completed in {time.time() - t0:.1f}s -> results/week2_summary.json")


if __name__ == "__main__":
    main()
