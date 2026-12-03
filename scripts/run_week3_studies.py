"""Week-3 Studies: Standalone MCP-Drift benchmark eval, Fractional Loss, Self-Bootstrapping Zero-Label Graph+Scorer, and Mode-B Escape Hatch."""

from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibrate_toolbox.adaptive_scorer import (
    StreamingCausalBayesHazardRouter,
    build_pair_feature_tensor,
)
from calibrate_toolbox.graph import candidate_set, critical_threshold, propagate_scores_batch
from calibrate_toolbox.mcp_drift import evaluate_drift_trace, load_mcp_drift_suite
from calibrate_toolbox.offline_crc import calibrate_offline_crc
from calibrate_toolbox.online_router import CurveTrackedACIRouter, RouterConfig
from scripts.run_week2_real_benchmarks import (
    equal_miss_fixed_k,
    fit_fold_models,
    load_bundles,
)

ROOT = Path(__file__).resolve().parent.parent
DRIFT_DIR = ROOT / "data" / "mcp_drift"
RESULTS_DIR = ROOT / "results"


def exp3_1_mcp_drift_eval() -> Dict:
    """Evaluate all 7 standalone MCP-Drift suites & Theorem 3 Optimal sigma_t vs Exponential Burst."""
    suites = [
        "taskbench_add_remove",
        "taskbench_paraphrase",
        "taskbench_confusables",
        "taskbench_workload_shift",
        "taskbench_combined",
        "bfcl_multiturn_combined",
        "mcpbench_combined",
    ]
    alpha = 0.10
    p_min = 0.06
    n_seeds = 6
    methods = [
        "Fixed Offline CRC",
        "Pointwise IPW-ACI",
        "Curve-Tracked (No Trigger)",
        "Ours (Exp Hash Trigger)",
        "Ours (Thm3 Optimal sigma_t)",
    ]
    out: Dict[str, Dict] = {}

    for sname in suites:
        suite = load_mcp_drift_suite(DRIFT_DIR / sname)
        g = suite.base_graph
        T = suite.scores.shape[0]
        k_sup = min(suite.num_tools, max(50, int(0.75 * suite.num_tools)))

        # Pre-drift calibration
        cal_prop = propagate_scores_batch(suite.cal_scores, g)
        cal_taus = np.array([critical_threshold(cal_prop[i], suite.cal_needed[i]) for i in range(len(cal_prop))])
        tau_fixed = calibrate_offline_crc(cal_taus, alpha)

        out[sname] = {}
        for m_name in methods:
            seed_res = []
            var_res = []
            for sd in range(n_seeds):
                if m_name == "Fixed Offline CRC":
                    losses, auds, toks = [], [], []
                    for t in range(T):
                        prop = propagate_scores_batch(suite.scores[t : t + 1], g)[0]
                        sel = candidate_set(prop, tau_fixed) & suite.active_masks[t]
                        losses.append(0.0 if np.all(sel[suite.needed_masks[t]]) else 1.0)
                        auds.append(False)
                        toks.append(float(np.sum(suite.tool_tokens[sel])))
                    ev = evaluate_drift_trace(losses, auds, toks, suite.shock_steps, alpha=alpha, p_min=0.0, window=100)
                    seed_res.append(ev)
                    var_res.append(0.0)
                else:
                    cfg = RouterConfig(
                        alpha=alpha,
                        eta=0.012 if "Pointwise" in m_name else 0.008,
                        p_min=p_min,
                        mode="mode_a",
                        use_curve_tracker=("Pointwise" not in m_name),
                        use_control_variate=True,
                        use_closure=True,
                        enable_drift_trigger=("Hash Trigger" in m_name or "Thm3" in m_name),
                        drift_schedule="optimal_sigma" if "Thm3" in m_name else "exponential",
                        drift_p_burst=0.50,
                        drift_decay=0.88,
                        drift_sigma_gain=0.25,
                        curve_decay=0.9990,
                        tau_init=tau_fixed,
                        curve_min_eff_audits=10.0,
                        k_sup=k_sup,
                    )
                    router = CurveTrackedACIRouter(cfg, seed=100 + sd)
                    losses, auds, toks = [], [], []
                    for t in range(T):
                        router.notify_server_schemas(suite.server_hashes[t])
                        # Inactive deprecated tools masked cleanly to 0
                        sc_t = suite.scores[t].copy()
                        sc_t[~suite.active_masks[t]] = 0.0
                        sr = router.step(sc_t, g, suite.needed_masks[t])
                        losses.append(sr.true_loss)
                        auds.append(sr.audited)
                        toks.append(sr.amortized_tokens)
                    ev = evaluate_drift_trace(losses, auds, toks, suite.shock_steps, alpha=alpha, p_min=p_min, window=100)
                    seed_res.append(ev)
                    var_res.append(float(np.mean(router.history_w_var)))

            rolled_mean = np.mean([r["rolled"] for r in seed_res], axis=0)
            out[sname][m_name] = {
                "overall_miss": float(np.mean([r["overall_miss"] for r in seed_res])),
                "pre_shock_miss": float(np.mean([r["pre_shock_miss"] for r in seed_res])),
                "max_peak_overshoot": float(np.mean([r["max_peak_overshoot"] for r in seed_res])),
                "mean_recovery_latency": float(np.mean([r["mean_recovery_latency"] for r in seed_res])),
                "audit_rate": float(np.mean([r["audit_rate"] for r in seed_res])),
                "excess_audit_rate": float(np.mean([r["excess_audit_rate"] for r in seed_res])),
                "net_tokens": float(np.mean([r["net_tokens"] for r in seed_res])),
                "cond_ipw_var": float(np.mean(var_res)),
                "rolled": rolled_mean.tolist(),
                "shock_steps": suite.shock_steps,
            }
        fx = out[sname]["Fixed Offline CRC"]
        no_tr = out[sname]["Curve-Tracked (No Trigger)"]
        ex_tr = out[sname]["Ours (Exp Hash Trigger)"]
        th3 = out[sname]["Ours (Thm3 Optimal sigma_t)"]
        print(
            f"[Exp3.1 Drift] {sname:24s} | Fixed peak+={fx['max_peak_overshoot']:.3f} | "
            f"NoTrig peak+={no_tr['max_peak_overshoot']:.3f} lat={no_tr['mean_recovery_latency']:4.0f} | "
            f"ExpTrig peak+={ex_tr['max_peak_overshoot']:.3f} aud={ex_tr['audit_rate']:.3f} var={ex_tr['cond_ipw_var']:.2f} | "
            f"Thm3Sig peak+={th3['max_peak_overshoot']:.3f} lat={th3['mean_recovery_latency']:4.0f} aud={th3['audit_rate']:.3f} var={th3['cond_ipw_var']:.2f}",
            flush=True,
        )
    return out


def exp3_2_fractional_loss(bundles: Dict[str, Dict]) -> Dict:
    """Compare Online 0-1 Chain-Miss vs Fractional Chain-Miss across all 5 real benchmarks."""
    out = {}
    alphas = [0.05, 0.10]
    rng = np.random.default_rng(321)

    for slug, b in bundles.items():
        ds_sub = b["ds"]
        needed = b["needed"]
        n_q = len(b["queries"])
        n_v = ds_sub.num_tools
        k_sup = max(50, int(b["k_sup_frac"] * n_v))
        n_tr = max(20, int(0.34 * n_q))
        n_cal = max(20, int(0.30 * n_q))
        use_prop = b["use_prop_post"]
        out[slug] = {}

        folds = []
        for sp in range(5):
            perm = rng.permutation(n_q)
            tr, cal, te = perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :]
            g_bi, s_haz = fit_fold_models(b, tr, slug, seed=sp)
            folds.append((cal, te, g_bi, s_haz))

        for ltype in ["chain", "frac"]:
            out[slug][ltype] = {}
            for a in alphas:
                chain_ms, frac_ms, amts, ftr_l = [], [], [], []
                for sp, (cal, te, g_bi, s_haz) in enumerate(folds):
                    stream = np.concatenate([cal, te])
                    if len(stream) < 350:
                        stream = np.tile(stream, 5)
                    nh = len(stream) // 2
                    cfg = RouterConfig(
                        alpha=a,
                        eta=0.003,
                        p_min=0.06,
                        mode="mode_a",
                        loss_type=ltype,
                        use_curve_tracker=True,
                        use_control_variate=True,
                        use_closure=use_prop,
                        curve_decay=0.9993,
                        tau_init=0.45,
                        curve_min_eff_audits=2.0,
                        k_sup=k_sup,
                        enable_drift_trigger=False,
                    )
                    router = CurveTrackedACIRouter(cfg, seed=10 + sp)
                    cms, fms, ams, ev_idx = [], [], [], []
                    for st_i, qi in enumerate(stream):
                        sr = router.step(s_haz[int(qi)], g_bi, needed[int(qi)])
                        if st_i >= nh:
                            nd_i = needed[int(qi)]
                            sel = sr.selected_mask
                            chain_m = 0.0 if np.all(sel[nd_i]) else 1.0
                            frac_m = 0.0 if not np.any(nd_i) else float(np.mean(~sel[nd_i]))
                            cms.append(chain_m)
                            fms.append(frac_m)
                            ams.append(sr.amortized_tokens)
                            ev_idx.append(int(qi))
                    ea = np.asarray(ev_idx, dtype=np.int64)
                    cm = float(np.mean(cms))
                    fm = float(np.mean(fms))
                    amt = float(np.mean(ams))
                    # Compare equal chain-miss for chain mode, and equal recall for frac mode
                    _, _, ftr = equal_miss_fixed_k(b["dense_strong"][ea], needed[ea], ds_sub.tool_tokens, cm)
                    chain_ms.append(cm)
                    frac_ms.append(fm)
                    amts.append(amt)
                    ftr_l.append(ftr)
                amt_m = float(np.mean(amts))
                ftr_m = float(np.mean(ftr_l))
                out[slug][ltype][f"{a:.2f}"] = {
                    "chain_miss": float(np.mean(chain_ms)),
                    "frac_miss": float(np.mean(frac_ms)),
                    "net_tokens": amt_m,
                    "sav_vs_fix_raw_pct": float(100.0 * (1.0 - amt_m / max(1e-9, ftr_m))),
                }
        c10 = out[slug]["chain"]["0.10"]
        f10 = out[slug]["frac"]["0.10"]
        print(
            f"[Exp3.2 FracLoss] {slug:16s} @0.10 | Chain: chain_m={c10['chain_miss']:.3f} frac_m={c10['frac_miss']:.3f} tok={c10['net_tokens']:6.0f} | "
            f"Frac: frac_m={f10['frac_miss']:.3f} chain_m={f10['chain_miss']:.3f} tok={f10['net_tokens']:6.0f} (sav_Raw={f10['sav_vs_fix_raw_pct']:+.1f}%)",
            flush=True,
        )
    return out


def exp3_3_zero_label_bootstrapping(bundles: Dict[str, Dict]) -> Dict:
    """Zero historical training examples: Prior-Only vs Streaming Scorer vs Streaming Scorer+Graph."""
    out = {}
    alpha = 0.10
    rng = np.random.default_rng(555)

    for slug in ["taskbench_pooled", "bfcl_multiturn", "mcpbench", "toolhop"]:
        b = bundles[slug]
        ds_sub = b["ds"]
        needed = b["needed"]
        n_q = len(b["queries"])
        n_v = ds_sub.num_tools
        k_sup = max(50, int(b["k_sup_frac"] * n_v))
        prop0 = propagate_scores_batch(b["hyb"], b["g_io"])
        X_0 = build_pair_feature_tensor(
            b["mats"], ds_sub, b["queries"], prop0, b["dense_strong"], b["cl_strong"]
        )

        modes = [
            "Prior Only (G_io)",
            "Streaming Scorer (Static G_io)",
            "Streaming Scorer + Online G_bi",
        ]
        out[slug] = {}
        perms = [rng.permutation(n_q) for _ in range(5)]

        for m_name in modes:
            ms_l, amt_l, fth_l, ftr_l, edges_l = [], [], [], [], []
            for sp, perm in enumerate(perms):
                stream = perm if n_q >= 500 else np.tile(perm, 4 if n_q >= 120 else 7)
                nh = len(stream) // 2
                cfg = RouterConfig(
                    alpha=alpha,
                    eta=0.004,
                    p_min=0.08,
                    mode="mode_a",
                    use_curve_tracker=True,
                    use_control_variate=True,
                    use_closure=True,
                    curve_decay=0.9990,
                    tau_init=0.45,
                    curve_min_eff_audits=4.0,
                    k_sup=k_sup,
                )
                if m_name == "Prior Only (G_io)":
                    router = CurveTrackedACIRouter(cfg, seed=sp)
                    ms, ams, ev_idx = [], [], []
                    for st_i, qi in enumerate(stream):
                        sr = router.step(b["hyb"][int(qi)], b["g_io"], needed[int(qi)])
                        if st_i >= nh:
                            ms.append(sr.true_loss); ams.append(sr.amortized_tokens); ev_idx.append(int(qi))
                    edges_l.append(len(b["g_io"].edges))
                else:
                    learn_g = "Online G_bi" in m_name
                    srouter = StreamingCausalBayesHazardRouter(
                        cfg,
                        warmup_audits=6,
                        refit_every_audits=4,
                        learn_graph_online=learn_g,
                        min_edge_count=2,
                        min_edge_prob=0.45,
                        seed=sp,
                    )
                    ms, ams, ev_idx = [], [], []
                    for st_i, qi in enumerate(stream):
                        so = srouter.step(X_0[int(qi)], b["hyb"][int(qi)], b["g_io"], needed[int(qi)])
                        if st_i >= nh:
                            ms.append(so.step_result.true_loss)
                            ams.append(so.step_result.amortized_tokens)
                            ev_idx.append(int(qi))
                    g_fin = srouter._learned_graph if srouter._learned_graph is not None else b["g_io"]
                    edges_l.append(len(g_fin.edges))
                ea = np.asarray(ev_idx, dtype=np.int64)
                mm = float(np.mean(ms))
                amt = float(np.mean(ams))
                _, _, fth = equal_miss_fixed_k(b["hyb"][ea], needed[ea], ds_sub.tool_tokens, mm)
                _, _, ftr = equal_miss_fixed_k(b["dense_strong"][ea], needed[ea], ds_sub.tool_tokens, mm)
                ms_l.append(mm); amt_l.append(amt); fth_l.append(fth); ftr_l.append(ftr)

            amt_m = float(np.mean(amt_l))
            fth_m = float(np.mean(fth_l))
            ftr_m = float(np.mean(ftr_l))
            out[slug][m_name] = {
                "miss_rate": float(np.mean(ms_l)),
                "net_tokens": amt_m,
                "sav_vs_fix_hyb_pct": float(100.0 * (1.0 - amt_m / max(1e-9, fth_m))),
                "sav_vs_fix_raw_pct": float(100.0 * (1.0 - amt_m / max(1e-9, ftr_m))),
                "avg_graph_edges": float(np.mean(edges_l)),
            }
        r0 = out[slug]["Prior Only (G_io)"]
        r1 = out[slug]["Streaming Scorer (Static G_io)"]
        r2 = out[slug]["Streaming Scorer + Online G_bi"]
        print(
            f"[Exp3.3 ZeroLabel] {slug:16s} | Prior: m={r0['miss_rate']:.3f} tok={r0['net_tokens']:6.0f} | "
            f"StreamScorer: m={r1['miss_rate']:.3f} tok={r1['net_tokens']:6.0f} ({r1['sav_vs_fix_raw_pct']:+.1f}%) | "
            f"+OnlineG_bi: m={r2['miss_rate']:.3f} tok={r2['net_tokens']:6.0f} ({r2['sav_vs_fix_raw_pct']:+.1f}%, edges={r2['avg_graph_edges']:.0f})",
            flush=True,
        )
    return out


def exp3_4_mode_b_escape_hatch(bundles: Dict[str, Dict]) -> Dict:
    """Mode B two-stage causal execution with request_more_tools escape hatch + Theorem 2 check."""
    out = {}
    alpha = 0.10
    rng = np.random.default_rng(707)
    p_llm_err = 0.08  # Intrinsic LLM execution failure even when all needed tools are exposed
    q_escape_grid = [0.0, 0.40, 0.70, 0.90]

    for slug in ["taskbench_pooled", "bfcl_multiturn", "mcpbench"]:
        b = bundles[slug]
        ds_sub = b["ds"]
        needed = b["needed"]
        n_q = len(b["queries"])
        n_v = ds_sub.num_tools
        k_sup = max(50, int(b["k_sup_frac"] * n_v))
        n_tr, n_cal = max(20, int(0.34 * n_q)), max(20, int(0.30 * n_q))
        use_prop = b["use_prop_post"]
        out[slug] = {}

        folds = []
        for sp in range(6):
            perm = rng.permutation(n_q)
            tr, cal, te = perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :]
            g_bi, s_haz = fit_fold_models(b, tr, slug, seed=sp)
            folds.append((cal, te, g_bi, s_haz))

        # Audit-free Theorem 2 sanity check vs Mode A vs Mode B(q_esc sweep)
        for q_esc in q_escape_grid:
            ms_l, suc_l, amt_l, var_l, esc_l = [], [], [], [], []
            for sp, (cal, te, g_bi, s_haz) in enumerate(folds):
                stream = np.concatenate([cal, te])
                if len(stream) < 350:
                    stream = np.tile(stream, 5)
                nh = len(stream) // 2
                cfg = RouterConfig(
                    alpha=alpha,
                    eta=0.004,
                    p_min=0.06,
                    mode="mode_b",
                    use_curve_tracker=True,
                    use_control_variate=True,
                    use_closure=use_prop,
                    curve_decay=0.9993,
                    tau_init=0.45,
                    curve_min_eff_audits=2.0,
                    k_sup=k_sup,
                    escalate_on_miss_signal=(q_esc > 0.0),
                )
                router = CurveTrackedACIRouter(cfg, seed=300 + sp)
                sim_rng = np.random.default_rng(900 + sp)

                def sim_agent(exposed_mask: np.ndarray, need_mask: np.ndarray):
                    has_all = bool(np.all(exposed_mask[need_mask]))
                    llm_ok = bool(sim_rng.random() >= p_llm_err)
                    success = has_all and llm_ok
                    # When missing tool causes failure, agent triggers request_more_tools w.p. q_esc
                    esc = float((not has_all) and (sim_rng.random() < q_esc))
                    low_c = float((not success) and (sim_rng.random() < 0.70))
                    return {
                        "success": success,
                        "fail_signal": float(not success),
                        "escape_signal": esc,
                        "low_conf": low_c,
                        "used_mask": need_mask & exposed_mask,
                    }

                ms, sucs, ams, escs = [], [], [], []
                for st_i, qi in enumerate(stream):
                    sr = router.step(s_haz[int(qi)], g_bi, needed[int(qi)], agent_sim_fn=sim_agent)
                    if st_i >= nh:
                        ms.append(sr.true_loss)
                        sucs.append(float(sr.task_success))
                        ams.append(sr.amortized_tokens)
                        escs.append(float(sr.escalated))
                ms_l.append(float(np.mean(ms)))
                suc_l.append(float(np.mean(sucs)))
                amt_l.append(float(np.mean(ams)))
                var_l.append(float(np.mean(router.history_w_var[nh:])))
                esc_l.append(float(np.mean(escs)))
            out[slug][f"q_esc={q_esc:.2f}"] = {
                "miss_rate": float(np.mean(ms_l)),
                "task_success": float(np.mean(suc_l)),
                "net_tokens": float(np.mean(amt_l)),
                "cond_ipw_var": float(np.mean(var_l)),
                "escalation_rate": float(np.mean(esc_l)),
                "full_context_ceiling": 1.0 - p_llm_err,
            }
        r0 = out[slug]["q_esc=0.00"]
        r9 = out[slug]["q_esc=0.90"]
        print(
            f"[Exp3.4 Escape] {slug:16s} (FullSucc=0.920) | q_esc=0.00: succ={r0['task_success']:.3f} var={r0['cond_ipw_var']:.2f} tok={r0['net_tokens']:6.0f} | "
            f"q_esc=0.90: succ={r9['task_success']:.3f} var={r9['cond_ipw_var']:.2f} tok={r9['net_tokens']:6.0f} (esc={r9['escalation_rate']:.3f})",
            flush=True,
        )
    return out


def make_week3_figures(e1: Dict, e2: Dict, e3: Dict, e4: Dict) -> None:
    plt.rcParams.update({"font.size": 9.3, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 7: Standalone MCP-Drift Regimes (TaskBench add_remove, paraphrase, confusables, workload_shift, combined, BFCL)
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.2))
    panels = [
        ("taskbench_add_remove", "TaskBench: Add / Remove Endpoints"),
        ("taskbench_paraphrase", "TaskBench: Docstring Paraphrase"),
        ("taskbench_confusables", "TaskBench: Confusable Shadows"),
        ("taskbench_workload_shift", "TaskBench: Silent Workload Shift"),
        ("taskbench_combined", "TaskBench: Combined Multi-Shock"),
        ("bfcl_multiturn_combined", "BFCL-MultiTurn: Combined Multi-Shock"),
    ]
    styles = [
        ("Fixed Offline CRC", "#7f8c8d", "--"),
        ("Pointwise IPW-ACI", "#e67e22", ":"),
        ("Curve-Tracked (No Trigger)", "#2980b9", "-."),
        ("Ours (Exp Hash Trigger)", "#16a085", "-"),
        ("Ours (Thm3 Optimal sigma_t)", "#c0392b", "-"),
    ]
    for ax, (sname, title) in zip(axes.flat, panels):
        d = e1[sname]
        for m_name, col, ls in styles:
            y = d[m_name]["rolled"]
            ax.plot(np.arange(len(y)) + 99, y, color=col, ls=ls, lw=1.8, label=m_name)
        for sk in d["Ours (Thm3 Optimal sigma_t)"]["shock_steps"]:
            ax.axvline(sk, color="#2c3e50", ls="--", lw=0.9, alpha=0.55)
        ax.axhline(0.10, color="#c0392b", ls=":", lw=1.0)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Round t")
        ax.set_ylabel("Rolling 100-Step Miss Rate")
        ax.set_ylim(0.0, max(0.35, min(0.65, max(max(d[m]["rolled"]) for m, _, _ in styles) * 1.1)))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("MCP-Drift Suite: Real Schema-Text Mutations Across All 4 Regimes", y=1.03, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(RESULTS_DIR / "fig7_week3_mcp_drift_suites.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Fig 8: (a) Fractional vs Chain-Miss Tokens, (b) Zero-Label Bootstrapping, (c) Mode-B Escape Variance, (d) Mode-B Task Success
    fig2, axes2 = plt.subplots(2, 2, figsize=(12.4, 8.4))

    ax = axes2[0, 0]
    b_list = ["taskbench_pooled", "bfcl_multiturn", "mcpbench", "livemcpbench", "toolhop"]
    x = np.arange(len(b_list))
    c_sav = [e2[s]["chain"]["0.10"]["sav_vs_fix_raw_pct"] for s in b_list]
    f_sav = [e2[s]["frac"]["0.10"]["sav_vs_fix_raw_pct"] for s in b_list]
    ax.bar(x - 0.18, c_sav, 0.34, color="#2980b9", label="0-1 Chain-Miss Control (alpha=0.10)")
    ax.bar(x + 0.18, f_sav, 0.34, color="#16a085", label="Fractional Miss Control (alpha=0.10)")
    ax.axhline(30.0, color="#c0392b", ls="--", lw=1.1, label="30% Target")
    ax.set_xticks(x)
    ax.set_xticklabels(["TaskBench", "BFCL", "MCP-Bench", "LiveMCP", "ToolHop"])
    ax.set_ylabel("Net Savings vs Equal-Miss Fixed-k (%)")
    ax.set_title("(a) Online 0-1 Chain vs Fractional Miss Control", fontweight="bold")
    ax.legend(fontsize=8)

    ax = axes2[0, 1]
    z_benches = ["taskbench_pooled", "bfcl_multiturn", "mcpbench", "toolhop"]
    xz = np.arange(len(z_benches))
    s_p = [e3[s]["Prior Only (G_io)"]["sav_vs_fix_raw_pct"] for s in z_benches]
    s_s = [e3[s]["Streaming Scorer (Static G_io)"]["sav_vs_fix_raw_pct"] for s in z_benches]
    s_g = [e3[s]["Streaming Scorer + Online G_bi"]["sav_vs_fix_raw_pct"] for s in z_benches]
    ax.bar(xz - 0.24, s_p, 0.23, color="#95a5a6", label="Zero-Shot Prior (G_io)")
    ax.bar(xz, s_s, 0.23, color="#e67e22", label="Streaming BayesHaz (Static G_io)")
    ax.bar(xz + 0.24, s_g, 0.23, color="#c0392b", label="Streaming BayesHaz + Online G_bi")
    ax.set_xticks(xz)
    ax.set_xticklabels(["TaskBench", "BFCL", "MCP-Bench", "ToolHop"])
    ax.set_ylabel("Net Savings vs Fixed-k (Strong Dense) %")
    ax.set_title("(b) Zero-Label Streaming Self-Bootstrapping", fontweight="bold")
    ax.legend(fontsize=8)

    qs = [0.0, 0.40, 0.70, 0.90]
    ax = axes2[1, 0]
    for s, lbl, col in [("taskbench_pooled", "TaskBench", "#2980b9"), ("bfcl_multiturn", "BFCL-MultiTurn", "#16a085"), ("mcpbench", "MCP-Bench", "#c0392b")]:
        ax.plot(qs, [e4[s][f"q_esc={q:.2f}"]["cond_ipw_var"] for q in qs], marker="o", lw=2.0, color=col, label=lbl)
    ax.set_xlabel("Escape-Hatch Trigger Rate q_esc (request_more_tools)")
    ax.set_ylabel("Conditional IPW Variance W_t")
    ax.set_title("(c) Mode-B Control-Variate Variance Shrinkage", fontweight="bold")
    ax.legend(fontsize=8)

    ax = axes2[1, 1]
    for s, lbl, col in [("taskbench_pooled", "TaskBench", "#2980b9"), ("bfcl_multiturn", "BFCL-MultiTurn", "#16a085"), ("mcpbench", "MCP-Bench", "#c0392b")]:
        ax.plot(qs, [e4[s][f"q_esc={q:.2f}"]["task_success"] for q in qs], marker="s", lw=2.0, color=col, label=lbl)
    ax.axhline(0.92, color="#2c3e50", ls="--", lw=1.1, label="Full Context Ceiling (0.92)")
    ax.set_xlabel("Escape-Hatch Trigger Rate q_esc (request_more_tools)")
    ax.set_ylabel("End-to-End Task Success Rate")
    ax.set_title("(d) Mode-B Inline Escape Repair Approaching Full Context", fontweight="bold")
    ax.legend(fontsize=8)

    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / "fig8_week3_frac_stream_escape.png", dpi=180, bbox_inches="tight")
    plt.close(fig2)


def main() -> None:
    t0 = time.time()
    print("--- Exp 3.1: Evaluating All 7 Standalone MCP-Drift Suites ---")
    e1 = exp3_1_mcp_drift_eval()

    print("\n--- Loading Real Benchmark Bundles for Exp 3.2 - 3.4 ---")
    bundles = load_bundles()
    print("\n--- Exp 3.2: Fractional vs 0-1 Chain-Miss Control ---")
    e2 = exp3_2_fractional_loss(bundles)
    print("\n--- Exp 3.3: Self-Bootstrapping Zero-Label Graph + Scorer ---")
    e3 = exp3_3_zero_label_bootstrapping(bundles)
    print("\n--- Exp 3.4: Mode-B request_more_tools Escape Hatch ---")
    e4 = exp3_4_mode_b_escape_hatch(bundles)

    make_week3_figures(e1, e2, e3, e4)

    compact_e1 = {
        sname: {
            m: {k: v for k, v in mv.items() if k != "rolled"}
            for m, mv in sv.items()
        }
        for sname, sv in e1.items()
    }
    summary = {
        "exp3_1_mcp_drift": compact_e1,
        "exp3_2_fractional": e2,
        "exp3_3_zero_label": e3,
        "exp3_4_mode_b_escape": e4,
        "elapsed_sec": float(time.time() - t0),
    }
    (RESULTS_DIR / "week3_studies_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWeek-3 logged studies completed in {time.time()-t0:.1f}s -> results/week3_studies_summary.json")


if __name__ == "__main__":
    main()
