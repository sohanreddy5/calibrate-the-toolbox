"""Week-3 Real Open-Weight 7B LLM End-to-End Agent Pilot (Qwen2.5-7B-Instruct-4bit via MLX)."""

from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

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
from calibrate_toolbox.agent_harness import (
    MLXChatBackend,
    build_bfcl_schemas,
    build_taskbench_schemas,
    build_toolhop_schemas_and_executors,
    run_bfcl_multiturn_episode,
    run_taskbench_planning_episode,
    run_toolhop_episode,
)
from calibrate_toolbox.benchmarks import load_bfcl_multiturn, load_taskbench, load_toolhop
from calibrate_toolbox.graph import candidate_set, critical_threshold, propagate_scores_batch
from calibrate_toolbox.graph_builder import (
    build_bidirectional_workflow_graph,
    build_schema_io_graph,
    merge_tool_graphs,
)
from calibrate_toolbox.offline_crc import calibrate_offline_crc
from calibrate_toolbox.routers import BM25Router
from scripts.run_week2_real_benchmarks import CACHE_DIR, make_sub_dataset

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def prepare_benchmark_fold(slug: str, ds, queries, raw_small, raw_bm25, raw_strong, cl_strong, dense_small_st, seed=2027, alpha=0.10):
    ds_sub = make_sub_dataset(ds, queries)
    needed = np.array([ds_sub.needed_mask(q) for q in queries], dtype=bool)
    bm25 = BM25Router(ds.tool_texts)
    mats = compute_clause_matrices(ds_sub, queries, dense_small_st, bm25, raw_small, raw_bm25)
    srv_s = compute_server_affinity(cl_strong, ds_sub.tool_servers)
    hyb = (
        0.55 * normalize_row_minmax(cl_strong)
        + 0.15 * normalize_row_minmax(mats["cl_d"])
        + 0.22 * normalize_row_minmax(mats["cl_b"])
        + 0.08 * normalize_row_minmax(srv_s)
    )
    g_io = build_schema_io_graph(
        ds_sub, dense_model=dense_small_st, top_k_in=2, sim_threshold=0.52, weighted=True, sem_floor=0.45, bidirectional_weight=0.75
    )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(queries))
    n_tr = int(0.34 * len(queries))
    n_cal = int(0.30 * len(queries))
    tr_idx, cal_idx, te_idx = perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :]

    g_bi = build_bidirectional_workflow_graph(
        ds_sub, tr_idx, min_cond_prob=0.32, max_partners_per_seed=2, weighted=False
    )
    g_use = merge_tool_graphs(g_bi, g_io, scale_factors=[1.0, 0.85])
    s_g = propagate_scores_batch(hyb, g_use)
    X_3d = build_pair_feature_tensor(mats, ds_sub, queries, s_g, raw_strong, cl_strong)
    s_haz = CausalBayesHazardScorer(seed=0).fit_predict_oof(X_3d, needed, tr_idx, s_g, ds_sub.tool_tokens)

    use_prop = slug == "toolhop"
    score_final = propagate_scores_batch(s_haz, g_bi) if use_prop else s_haz
    taus = np.array([critical_threshold(score_final[i], needed[i]) for i in cal_idx])
    tau_off = calibrate_offline_crc(taus, alpha=alpha)
    return ds_sub, needed, hyb, score_final, cal_idx, te_idx, tau_off


def summarize_runs(runs: List[Dict]) -> Dict:
    return {
        "n": len(runs),
        "exact_match": float(np.mean([float(r["exact_match"]) for r in runs])),
        "chain_recall": float(np.mean([r["chain_recall"] for r in runs])),
        "chain_f1": float(np.mean([r["chain_f1"] for r in runs])),
        "prompt_tokens": float(np.mean([r["prompt_tokens"] for r in runs])),
        "completion_tokens": float(np.mean([r["completion_tokens"] for r in runs])),
        "latency_ms": float(np.mean([r["latency_ms"] for r in runs])),
        "escape_rate": float(np.mean([float(r["escape_triggered"]) for r in runs])),
        "avg_exposed_tools": float(np.mean([r["exposed_count"] for r in runs])),
        "theoretical_miss": float(np.mean([r["theoretical_miss"] for r in runs])),
    }


def plot_week3_llm_end2end(summary: Dict, out_path: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})
    panels = []
    if "taskbench_pooled" in summary:
        panels.append(("TaskBench-Pooled (V=103, alpha=0.10)", summary["taskbench_pooled"], "chain_f1", "Chain F1"))
    if "bfcl_multiturn" in summary:
        panels.append(("BFCL-MultiTurn (V=153, alpha=0.10)", summary["bfcl_multiturn"], "chain_f1", "Chain F1"))
    if "toolhop" in summary:
        th_alpha = summary["toolhop"].get("config", {}).get("alpha", 0.25)
        panels.append((f"ToolHop Exec (V=622, alpha={th_alpha:.2f})", summary["toolhop"], "chain_recall", "Tool Chain Recall"))
    if not panels:
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 4.4), squeeze=False)
    palette = ["#4c566a", "#bf616a", "#2e7d32", "#1565c0"]
    markers = ["s", "o", "^", "D"]
    for idx, (title, block, metric_k, ylab) in enumerate(panels):
        ax = axes[0, idx]
        arm_keys = [k for k in block.keys() if k not in ("diagnostics", "config")]
        for ai, arm in enumerate(arm_keys):
            r = block[arm]
            tok = r["prompt_tokens"]
            val = r[metric_k]
            ax.scatter(
                tok,
                val,
                s=115,
                color=palette[ai % len(palette)],
                marker=markers[ai % len(markers)],
                edgecolor="black",
                linewidth=0.7,
                label=f"{arm} (EM={r['exact_match']:.2f}, k={r['avg_exposed_tools']:.1f}, {r['latency_ms']/1000.0:.1f}s)",
                zorder=4,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Actual Prefill BPE Tokens (Qwen2.5-7B)")
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.04, 1.06)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True)

    fig.suptitle(
        "Week 3 End-to-End 7B Open-Weight Agent Verification (Qwen2.5-7B-Instruct-4bit, MLX)",
        fontweight="bold",
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tb", type=int, default=20)
    parser.add_argument("--n-bfcl", type=int, default=16)
    parser.add_argument("--n-th", type=int, default=8)
    parser.add_argument("--model", type=str, default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    args = parser.parse_args()

    t0 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dense_small = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)

    print(f"Loading MLX LLM backend: {args.model}...", flush=True)
    backend = MLXChatBackend(args.model)

    summary: Dict[str, Dict] = {"model": args.model}

    # --- 1. TaskBench-Pooled End-to-End Orchestration (True Full Context V=103 vs Fixed-k vs Ours) ---
    if args.n_tb > 0:
        ds_tb = load_taskbench("pooled")
        z = np.load(CACHE_DIR / "taskbench_pooled.npz")
        zs = np.load(CACHE_DIR / "taskbench_pooled_bge_large.npz")
        qs = [ds_tb.queries[int(i)] for i in z["sel_idx"]]
        ds_sub, needed, hyb, score_final, _, te_idx, tau_off = prepare_benchmark_fold(
            "taskbench_pooled",
            ds_tb,
            qs,
            np.asarray(z["dense"], np.float64),
            np.asarray(z["bm25"], np.float64),
            np.asarray(zs["raw_dense"], np.float64),
            np.asarray(zs["clause_dense"], np.float64),
            dense_small,
        )
        tb_schemas, _ = build_taskbench_schemas(ds_sub, "pooled")
        eval_indices = te_idx[: args.n_tb]

        arms_tb = ["Full Context (V=103)", "Fixed Top-15", "Ours Mode A (alpha=0.10)", "Ours Mode B (+Escape)"]
        runs_tb: Dict[str, List[Dict]] = {a: [] for a in arms_tb}
        invariance_jacc = []
        invariance_cond_exact = []
        ref_suff_hits = []

        for step_num, qi in enumerate(eval_indices):
            q = ds_sub.queries[int(qi)]
            nd = needed[int(qi)]
            sc_row = score_final[int(qi)]
            hyb_row = hyb[int(qi)]

            m_full = np.ones(ds_sub.num_tools, dtype=bool)
            top15 = np.argpartition(hyb_row, -15)[-15:]
            m_fix15 = np.zeros(ds_sub.num_tools, dtype=bool); m_fix15[top15] = True
            m_ours = candidate_set(sc_row, tau_off)
            if not np.any(m_ours):
                m_ours[int(np.argmax(sc_row))] = True
            # Mode B escalation superset C_aud = C_sup(top-80 hyb) union C_tau
            top80 = np.argpartition(hyb_row, -80)[-80:]
            m_aud = m_ours.copy(); m_aud[top80] = True

            arm_configs = [
                ("Full Context (V=103)", m_full, None, False),
                ("Fixed Top-15", m_fix15, None, False),
                ("Ours Mode A (alpha=0.10)", m_ours, None, False),
                ("Ours Mode B (+Escape)", m_ours, m_aud, True),
            ]
            res_map = {}
            for arm_lbl, mask, esc_mask, esc_en in arm_configs:
                backend.reset_cache()
                ep = run_taskbench_planning_episode(
                    backend,
                    q.query_text,
                    nd,
                    ds_sub.tool_names,
                    tb_schemas,
                    exposed_mask=mask,
                    escalate_mask=esc_mask,
                    enable_escape_hatch=esc_en,
                )
                rec = {
                    "exact_match": ep.exact_match,
                    "chain_recall": ep.chain_recall,
                    "chain_f1": ep.chain_f1,
                    "prompt_tokens": ep.prompt_tokens,
                    "completion_tokens": ep.completion_tokens,
                    "latency_ms": ep.total_latency_ms,
                    "escape_triggered": ep.escape_triggered,
                    "exposed_count": int(np.sum(mask)),
                    "theoretical_miss": 0.0 if np.all(mask[nd]) else 1.0,
                    "used_mask": ep.used_mask,
                }
                runs_tb[arm_lbl].append(rec)
                res_map[arm_lbl] = rec

            # Tool-use invariance & live reference sufficiency
            u_full = res_map["Full Context (V=103)"]["used_mask"]
            u_ours = res_map["Ours Mode A (alpha=0.10)"]["used_mask"]
            union = int(np.sum(u_full | u_ours))
            inter = int(np.sum(u_full & u_ours))
            invariance_jacc.append(1.0 if union == 0 else inter / union)
            if res_map["Ours Mode A (alpha=0.10)"]["theoretical_miss"] == 0.0:
                invariance_cond_exact.append(1.0 if np.array_equal(u_full, u_ours) else 0.0)
            ref_suff_hits.append(1.0 if np.all(m_aud[u_full]) else 0.0)

            if (step_num + 1) % 5 == 0 or step_num + 1 == len(eval_indices):
                print(
                    f"[TaskBench {step_num+1:2d}/{len(eval_indices)}] "
                    f"Full F1={np.mean([r['chain_f1'] for r in runs_tb['Full Context (V=103)']]):.3f} "
                    f"OursA F1={np.mean([r['chain_f1'] for r in runs_tb['Ours Mode A (alpha=0.10)']]):.3f} "
                    f"OursB F1={np.mean([r['chain_f1'] for r in runs_tb['Ours Mode B (+Escape)']]):.3f}",
                    flush=True,
                )

        tb_sum = {a: summarize_runs(runs_tb[a]) for a in arms_tb}
        tb_sum["diagnostics"] = {
            "tool_use_invariance_jaccard": float(np.mean(invariance_jacc)),
            "tool_use_cond_exact_agreement": float(np.mean(invariance_cond_exact)) if invariance_cond_exact else 0.0,
            "live_reference_sufficiency": float(np.mean(ref_suff_hits)),
        }
        summary["taskbench_pooled"] = tb_sum
        summary["elapsed_sec"] = float(time.time() - t0)
        (RESULTS_DIR / "week3_llm_pilot.json").write_text(json.dumps(summary, indent=2))
        plot_week3_llm_end2end(summary, RESULTS_DIR / "fig9_week3_llm_end2end.png")
        print("\n=== TaskBench-Pooled End-to-End 7B Results ===")
        for a in arms_tb:
            r = tb_sum[a]
            print(
                f"  {a:26s} | Exact={r['exact_match']:.3f} F1={r['chain_f1']:.3f} | "
                f"Tok={r['prompt_tokens']:6.0f} Lat={r['latency_ms']:5.0f}ms | Esc={r['escape_rate']:.3f} | k_exp={r['avg_exposed_tools']:4.1f}"
            )
        print("  Diagnostics:", tb_sum["diagnostics"])

    # --- 2. BFCL Multi-Turn Conversational Orchestration (True Full Context V=153 vs Fixed-k vs Ours) ---
    if args.n_bfcl > 0:
        ds_bf = load_bfcl_multiturn()
        z = np.load(CACHE_DIR / "bfcl_multiturn.npz")
        zs = np.load(CACHE_DIR / "bfcl_multiturn_bge_large.npz")
        qs = [ds_bf.queries[int(i)] for i in z["sel_idx"]]
        ds_sub, needed, hyb, score_final, _, te_idx, tau_off = prepare_benchmark_fold(
            "bfcl_multiturn",
            ds_bf,
            qs,
            np.asarray(z["dense"], np.float64),
            np.asarray(z["bm25"], np.float64),
            np.asarray(zs["raw_dense"], np.float64),
            np.asarray(zs["clause_dense"], np.float64),
            dense_small,
            alpha=0.10,
        )
        bf_schemas, bf_turns = build_bfcl_schemas(ds_bf)
        eval_indices = te_idx[: args.n_bfcl]

        arms_bf = ["Full Context (V=153)", "Fixed Top-15", "Ours Mode A (alpha=0.10)", "Ours Mode B (+Escape)"]
        runs_bf: Dict[str, List[Dict]] = {a: [] for a in arms_bf}
        bf_jacc = []
        bf_cond_exact = []
        bf_ref_suff = []

        for step_num, qi in enumerate(eval_indices):
            q = ds_sub.queries[int(qi)]
            turns = bf_turns[q.query_id]
            nd = needed[int(qi)]
            sc_row = score_final[int(qi)]
            hyb_row = hyb[int(qi)]

            m_full = np.ones(ds_sub.num_tools, dtype=bool)
            top15 = np.argpartition(hyb_row, -15)[-15:]
            m_fix15 = np.zeros(ds_sub.num_tools, dtype=bool); m_fix15[top15] = True
            m_ours = candidate_set(sc_row, tau_off)
            if not np.any(m_ours):
                m_ours[int(np.argmax(sc_row))] = True
            top60 = np.argpartition(hyb_row, -60)[-60:]
            m_aud = m_ours.copy(); m_aud[top60] = True

            arm_configs = [
                ("Full Context (V=153)", m_full, None, False),
                ("Fixed Top-15", m_fix15, None, False),
                ("Ours Mode A (alpha=0.10)", m_ours, None, False),
                ("Ours Mode B (+Escape)", m_ours, m_aud, True),
            ]
            res_map = {}
            for arm_lbl, mask, esc_mask, esc_en in arm_configs:
                backend.reset_cache()
                ep = run_bfcl_multiturn_episode(
                    backend,
                    turns,
                    nd,
                    ds_sub.tool_names,
                    bf_schemas,
                    exposed_mask=mask,
                    escalate_mask=esc_mask,
                    enable_escape_hatch=esc_en,
                )
                rec = {
                    "exact_match": ep.exact_match,
                    "chain_recall": ep.chain_recall,
                    "chain_f1": ep.chain_f1,
                    "prompt_tokens": ep.prompt_tokens,
                    "completion_tokens": ep.completion_tokens,
                    "latency_ms": ep.total_latency_ms,
                    "escape_triggered": ep.escape_triggered,
                    "exposed_count": int(np.sum(mask)),
                    "theoretical_miss": 0.0 if np.all(mask[nd]) else 1.0,
                    "used_mask": ep.used_mask,
                }
                runs_bf[arm_lbl].append(rec)
                res_map[arm_lbl] = rec

            u_full = res_map["Full Context (V=153)"]["used_mask"]
            u_ours = res_map["Ours Mode A (alpha=0.10)"]["used_mask"]
            union = int(np.sum(u_full | u_ours))
            inter = int(np.sum(u_full & u_ours))
            bf_jacc.append(1.0 if union == 0 else inter / union)
            if res_map["Ours Mode A (alpha=0.10)"]["theoretical_miss"] == 0.0:
                bf_cond_exact.append(1.0 if np.array_equal(u_full, u_ours) else 0.0)
            bf_ref_suff.append(1.0 if np.all(m_aud[u_full]) else 0.0)

            if (step_num + 1) % 5 == 0 or step_num + 1 == len(eval_indices):
                print(
                    f"[BFCL-MT   {step_num+1:2d}/{len(eval_indices)}] "
                    f"Full F1={np.mean([r['chain_f1'] for r in runs_bf['Full Context (V=153)']]):.3f} "
                    f"OursA F1={np.mean([r['chain_f1'] for r in runs_bf['Ours Mode A (alpha=0.10)']]):.3f} "
                    f"OursB F1={np.mean([r['chain_f1'] for r in runs_bf['Ours Mode B (+Escape)']]):.3f}",
                    flush=True,
                )

        bf_sum = {a: summarize_runs(runs_bf[a]) for a in arms_bf}
        bf_sum["diagnostics"] = {
            "tool_use_invariance_jaccard": float(np.mean(bf_jacc)),
            "tool_use_cond_exact_agreement": float(np.mean(bf_cond_exact)) if bf_cond_exact else 0.0,
            "live_reference_sufficiency": float(np.mean(bf_ref_suff)),
        }
        summary["bfcl_multiturn"] = bf_sum
        summary["elapsed_sec"] = float(time.time() - t0)
        (RESULTS_DIR / "week3_llm_pilot.json").write_text(json.dumps(summary, indent=2))
        plot_week3_llm_end2end(summary, RESULTS_DIR / "fig9_week3_llm_end2end.png")
        print("\n=== BFCL-MultiTurn End-to-End 7B Results ===")
        for a in arms_bf:
            r = bf_sum[a]
            print(
                f"  {a:26s} | Exact={r['exact_match']:.3f} F1={r['chain_f1']:.3f} | "
                f"Tok={r['prompt_tokens']:6.0f} Lat={r['latency_ms']:5.0f}ms | Esc={r['escape_rate']:.3f} | k_exp={r['avg_exposed_tools']:4.1f}"
            )
        print("  Diagnostics:", bf_sum["diagnostics"])

    # --- 3. ToolHop Executable Multi-Turn Python Agent (V=622, alpha=0.25) ---
    if args.n_th > 0:
        ds_th = load_toolhop()
        z = np.load(CACHE_DIR / "toolhop.npz")
        zs = np.load(CACHE_DIR / "toolhop_bge_large.npz")
        qs = [ds_th.queries[int(i)] for i in z["sel_idx"]]
        ds_sub, needed, hyb, score_final, _, te_idx, tau_off = prepare_benchmark_fold(
            "toolhop",
            ds_th,
            qs,
            np.asarray(z["dense"], np.float64),
            np.asarray(z["bm25"], np.float64),
            np.asarray(zs["raw_dense"], np.float64),
            np.asarray(zs["clause_dense"], np.float64),
            dense_small,
            alpha=0.25,
        )
        th_schemas, per_q = build_toolhop_schemas_and_executors(ds_th, compact=True)

        eval_indices = te_idx[: args.n_th]
        arms_th = ["Fixed Top-20", "Fixed Top-60", "Ours Mode A (alpha=0.25)", "Ours Mode B (+Escape)"]
        runs_th: Dict[str, List[Dict]] = {a: [] for a in arms_th}

        for step_num, qi in enumerate(eval_indices):
            q = ds_sub.queries[int(qi)]
            meta = per_q[q.query_id]
            nd = needed[int(qi)]
            sc_row = score_final[int(qi)]
            hyb_row = hyb[int(qi)]

            m_fix20 = np.zeros(ds_sub.num_tools, dtype=bool)
            m_fix20[np.argpartition(hyb_row, -20)[-20:]] = True
            m_fix60 = np.zeros(ds_sub.num_tools, dtype=bool)
            m_fix60[np.argpartition(hyb_row, -60)[-60:]] = True
            m_ours = candidate_set(sc_row, tau_off)
            if not np.any(m_ours):
                m_ours[int(np.argmax(sc_row))] = True
            top80 = np.argpartition(sc_row, -80)[-80:]
            m_aud = m_ours.copy(); m_aud[top80] = True

            arm_configs = [
                ("Fixed Top-20", m_fix20, None, False),
                ("Fixed Top-60", m_fix60, None, False),
                ("Ours Mode A (alpha=0.25)", m_ours, None, False),
                ("Ours Mode B (+Escape)", m_ours, m_aud, True),
            ]
            for arm_lbl, mask, esc_mask, esc_en in arm_configs:
                backend.reset_cache()
                ep = run_toolhop_episode(
                    backend,
                    q.query_text,
                    meta["answer"],
                    nd,
                    ds_sub.tool_names,
                    th_schemas,
                    meta["functions"],
                    exposed_mask=mask,
                    escalate_mask=esc_mask,
                    enable_escape_hatch=esc_en,
                    max_turns=6,
                )
                runs_th[arm_lbl].append(
                    {
                        "exact_match": ep.exact_match,
                        "chain_recall": ep.chain_recall,
                        "chain_f1": ep.chain_f1,
                        "prompt_tokens": ep.prompt_tokens,
                        "completion_tokens": ep.completion_tokens,
                        "latency_ms": ep.total_latency_ms,
                        "escape_triggered": ep.escape_triggered,
                        "exposed_count": int(np.sum(mask)),
                        "theoretical_miss": 0.0 if np.all(mask[nd]) else 1.0,
                    }
                )
            print(
                f"[ToolHop  {step_num+1:2d}/{len(eval_indices)}] "
                f"Fix20 Rec={np.mean([r['chain_recall'] for r in runs_th['Fixed Top-20']]):.3f} "
                f"Fix60 Rec={np.mean([r['chain_recall'] for r in runs_th['Fixed Top-60']]):.3f} "
                f"OursA Rec={np.mean([r['chain_recall'] for r in runs_th['Ours Mode A (alpha=0.25)']]):.3f} "
                f"OursB Rec={np.mean([r['chain_recall'] for r in runs_th['Ours Mode B (+Escape)']]):.3f}",
                flush=True,
            )

        th_sum = {a: summarize_runs(runs_th[a]) for a in arms_th}
        th_sum["config"] = {"alpha": 0.25, "tau": float(tau_off), "full_context_impossible": True}
        summary["toolhop"] = th_sum
        print("\n=== ToolHop Executable Multi-Turn 7B Results (alpha=0.25) ===")
        for a in arms_th:
            r = th_sum[a]
            print(
                f"  {a:26s} | Exact={r['exact_match']:.3f} ChainRec={r['chain_recall']:.3f} | "
                f"Tok={r['prompt_tokens']:6.0f} Lat={r['latency_ms']:5.0f}ms | Esc={r['escape_rate']:.3f} | k_exp={r['avg_exposed_tools']:4.1f}"
            )

    summary["elapsed_sec"] = float(time.time() - t0)
    (RESULTS_DIR / "week3_llm_pilot.json").write_text(json.dumps(summary, indent=2))
    plot_week3_llm_end2end(summary, RESULTS_DIR / "fig9_week3_llm_end2end.png")
    print(f"\nSaved Week-3 LLM Pilot results & fig9 in {summary['elapsed_sec']:.1f}s -> results/week3_llm_pilot.json")


if __name__ == "__main__":
    main()
