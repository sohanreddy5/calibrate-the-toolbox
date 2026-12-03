"""Week-1 comprehensive verification & kill-check suite for Calibrate the Toolbox."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibrate_toolbox.baselines import (
    AdaptiveKRouter,
    FixedTopKRouter,
    FullContextRouter,
    UncalibratedClosureRouter,
)
from calibrate_toolbox.graph import (
    ToolGraph,
    candidate_set,
    critical_threshold,
    loss_from_critical,
    propagate_scores,
)
from calibrate_toolbox.offline_crc import calibrate_offline_crc
from calibrate_toolbox.online_router import CurveTrackedACIRouter, RouterConfig
from calibrate_toolbox.sim_env import MCPEnvironment


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_exp1_offline_validity_and_graph_invariance() -> Dict:
    """200 random splits across alpha in [0.02, 0.20] and corrupted/weighted graphs."""
    env = MCPEnvironment(num_servers=15, tools_per_server=16, seed=101)
    # Pre-generate 1200 exchangeable queries
    queries = [env.sample_query(env.true_graph) for _ in range(1200)]

    graphs = {
        "Clean G*": env.true_graph,
        "Missing 30% edges": env.apply_corrupted_graph(drop_frac=0.30),
        "Spurious +30% edges": env.apply_corrupted_graph(add_spurious_frac=0.30),
        "Spurious +30% (w=0.6)": env.apply_corrupted_graph(add_spurious_frac=0.30, edge_weight=0.6),
        "Random cyclic graph": ToolGraph(
            num_tools=env.num_tools,
            edges=[(i, (i * 7 + 3) % env.num_tools) for i in range(env.num_tools)],
            tool_servers=env.tool_servers,
            tool_tokens=env.tool_tokens,
        ),
    }

    alphas = [0.02, 0.05, 0.10, 0.15, 0.20]
    rng = np.random.default_rng(77)
    out: Dict[str, Dict[str, Dict[str, float]]] = {}

    for g_name, graph in graphs.items():
        props = np.array([propagate_scores(q.scores, graph) for q in queries])
        tau_stars = np.array([critical_threshold(props[i], queries[i].needed_mask) for i in range(len(queries))])
        out[g_name] = {}
        for alpha in alphas:
            miss_rates = []
            tok_means = []
            for _ in range(200):
                perm = rng.permutation(len(queries))
                cal_idx, test_idx = perm[:400], perm[400:]
                tau_hat = calibrate_offline_crc(tau_stars[cal_idx], alpha)
                test_losses = (tau_hat > tau_stars[test_idx]).astype(np.float64)
                miss_rates.append(float(np.mean(test_losses)))
                if tau_hat <= 0.0:
                    toks_mean = float(np.sum(graph.tool_tokens))
                elif tau_hat > 1.0:
                    toks_mean = 0.0
                else:
                    toks_mean = float(np.mean((props[test_idx] >= tau_hat) @ graph.tool_tokens))
                tok_means.append(toks_mean)
            out[g_name][f"{alpha:.2f}"] = {
                "mean_miss": float(np.mean(miss_rates)),
                "p95_miss": float(np.percentile(miss_rates, 95)),
                "std_miss": float(np.std(miss_rates)),
                "mean_tokens": float(np.mean(tok_means)),
            }
    return out


def run_exp2_pareto_killcheck() -> Dict:
    """Compare Pareto frontier of Miss Rate vs Net Amortized Tokens vs Task Success."""
    T = 1500
    n_seeds = 8
    alphas = [0.03, 0.05, 0.10, 0.15, 0.20]

    # Pre-sample episodes per seed so every method sees identical query streams
    episodes = []
    for seed in range(n_seeds):
        env = MCPEnvironment(num_servers=15, tools_per_server=16, seed=500 + seed)
        qs = [env.sample_query(env.true_graph) for _ in range(T)]
        episodes.append((env, qs))

    def eval_static_router(router_obj) -> Dict[str, float]:
        misses, toks, succs = [], [], []
        for env, qs in episodes:
            for q in qs:
                mask = router_obj.select(q.scores, q.graph)
                miss = 0.0 if np.all(mask[q.needed_mask]) else 1.0
                sim = env.simulate_agent_execution(mask, q.needed_mask, escape_hatch_prob=0.0)
                misses.append(miss)
                toks.append(float(np.sum(q.graph.tool_tokens[mask])))
                succs.append(1.0 if sim["success"] else 0.0)
        return {
            "miss_rate": float(np.mean(misses)),
            "net_tokens": float(np.mean(toks)),
            "task_success": float(np.mean(succs)),
        }

    results: Dict[str, object] = {"baselines": {}, "online": {}}

    # Static baselines
    results["baselines"]["Full Context"] = eval_static_router(FullContextRouter())
    for k in [3, 5, 10, 15, 20, 30, 50, 80, 120, 160, 200]:
        results["baselines"][f"Fixed top-{k}"] = eval_static_router(FixedTopKRouter(k, use_closure=False))
        if k <= 120:
            results["baselines"][f"Top-{k} + Closure (Uncal)"] = eval_static_router(
                UncalibratedClosureRouter(top_k=k)
            )
    results["baselines"]["Adaptive-k (raw)"] = eval_static_router(
        AdaptiveKRouter(k_min=2, k_max=60, buffer=2, use_closure=False)
    )
    results["baselines"]["Adaptive-k + Closure"] = eval_static_router(
        AdaptiveKRouter(k_min=2, k_max=60, buffer=2, use_closure=True)
    )

    # Online methods swept across alphas
    online_specs = {
        "Conformal No-Closure": dict(mode="mode_a", p_min=0.05, use_curve_tracker=True, use_closure=False, use_control_variate=True),
        "Pointwise IPW-ACI": dict(mode="mode_a", p_min=0.05, use_curve_tracker=False, use_closure=True, use_control_variate=True),
        "Ours (Mode A, p=5%)": dict(mode="mode_a", p_min=0.05, use_curve_tracker=True, use_closure=True, use_control_variate=True),
        "Ours (Mode B + Esc, p=5%)": dict(mode="mode_b", p_min=0.05, use_curve_tracker=True, use_closure=True, use_control_variate=True),
        "Oracle Full-Info (p=100%)": dict(mode="mode_a", p_min=1.0, use_curve_tracker=True, use_closure=True, use_control_variate=False),
    }

    for name, spec in online_specs.items():
        results["online"][name] = {}
        for alpha in alphas:
            seed_miss, seed_tok, seed_sel_tok, seed_succ, seed_aud = [], [], [], [], []
            eta_val = 0.03 if spec["p_min"] == 1.0 else 0.015
            for s_idx, (env, qs) in enumerate(episodes):
                cfg = RouterConfig(
                    alpha=alpha,
                    eta=eta_val,
                    p_min=spec["p_min"],
                    mode=spec["mode"],
                    use_curve_tracker=spec["use_curve_tracker"],
                    use_closure=spec["use_closure"],
                    use_control_variate=spec["use_control_variate"],
                    k_sup=50,
                    escalate_on_miss_signal=(spec["mode"] == "mode_b"),
                )
                router = CurveTrackedACIRouter(cfg, seed=200 + s_idx)
                m_l, t_l, st_l, sc_l, a_l = [], [], [], [], []
                for q in qs:
                    res = router.step(
                        q.scores,
                        q.graph,
                        q.needed_mask,
                        agent_sim_fn=lambda exp, need, e=env: e.simulate_agent_execution(
                            exp, need, escape_hatch_prob=0.35 if spec["mode"] == "mode_b" else 0.0
                        ),
                    )
                    m_l.append(res.true_loss)
                    t_l.append(res.amortized_tokens)
                    st_l.append(res.selected_tokens)
                    sc_l.append(1.0 if res.task_success else 0.0)
                    a_l.append(1.0 if res.audited else 0.0)
                seed_miss.append(float(np.mean(m_l)))
                seed_tok.append(float(np.mean(t_l)))
                seed_sel_tok.append(float(np.mean(st_l)))
                seed_succ.append(float(np.mean(sc_l)))
                seed_aud.append(float(np.mean(a_l)))
            results["online"][name][f"{alpha:.2f}"] = {
                "miss_rate": float(np.mean(seed_miss)),
                "miss_std": float(np.std(seed_miss)),
                "net_tokens": float(np.mean(seed_tok)),
                "selected_tokens": float(np.mean(seed_sel_tok)),
                "task_success": float(np.mean(seed_succ)),
                "audit_rate": float(np.mean(seed_aud)),
            }

    return results


def run_exp3_mcp_drift() -> Dict:
    """MCP-Drift stress test: Paraphrase (t=600), Confusable Add/Dup (t=1200), Workload Shift (t=1800)."""
    T = 2400
    n_seeds = 12
    alpha = 0.10
    win = 150

    methods = {
        "Fixed Offline CRC": None,
        "Pointwise IPW-ACI": dict(use_curve_tracker=False, enable_drift_trigger=False, eta=0.015),
        "Curve-Tracked (No Trigger)": dict(use_curve_tracker=True, enable_drift_trigger=False, eta=0.015),
        "Ours (Curve + Hash Trigger)": dict(use_curve_tracker=True, enable_drift_trigger=True, eta=0.015),
    }

    traces: Dict[str, np.ndarray] = {m: np.zeros((n_seeds, T)) for m in methods}
    audit_counts: Dict[str, List[float]] = {m: [] for m in methods}

    for s_idx in range(n_seeds):
        env = MCPEnvironment(num_servers=15, tools_per_server=16, seed=900 + s_idx)
        # Offline calibration set of 300 pre-drift queries
        cal_qs = [env.sample_query(env.true_graph) for _ in range(300)]
        cal_taus = np.array([
            critical_threshold(propagate_scores(q.scores, q.graph), q.needed_mask) for q in cal_qs
        ])
        tau_fixed = calibrate_offline_crc(cal_taus, alpha)

        # Build shared drifted query stream of length T
        qs = []
        hash_snapshots = []
        for t in range(T):
            if t == 600:
                env.inject_drift_paraphrase([0, 1, 2, 3, 4], penalty=0.25)
            elif t == 1200:
                env.inject_drift_confusables([5, 6, 7, 8], boost=0.30)
                env.inject_drift_paraphrase([5, 6], penalty=0.15)
            elif t == 1800:
                env.inject_workload_shift()
            qs.append(env.sample_query(env.true_graph))
            hash_snapshots.append(dict(env.server_hashes))

        for m_name, m_cfg in methods.items():
            if m_cfg is None:
                # Fixed offline threshold
                for t, q in enumerate(qs):
                    prop = propagate_scores(q.scores, q.graph)
                    t_star = critical_threshold(prop, q.needed_mask)
                    traces[m_name][s_idx, t] = loss_from_critical(tau_fixed, t_star)
                audit_counts[m_name].append(0.0)
            else:
                cfg = RouterConfig(
                    alpha=alpha,
                    eta=m_cfg["eta"],
                    p_min=0.05,
                    mode="mode_a",
                    use_curve_tracker=m_cfg["use_curve_tracker"],
                    enable_drift_trigger=m_cfg["enable_drift_trigger"],
                    drift_p_burst=0.50,
                    drift_decay=0.88,
                    k_sup=50,
                )
                router = CurveTrackedACIRouter(cfg, seed=100 + s_idx)
                n_aud = 0
                for t, q in enumerate(qs):
                    router.notify_server_schemas(hash_snapshots[t])
                    res = router.step(q.scores, q.graph, q.needed_mask)
                    traces[m_name][s_idx, t] = res.true_loss
                    if res.audited:
                        n_aud += 1
                audit_counts[m_name].append(n_aud / T)

    # Compute rolling windowed means across seeds
    summary: Dict[str, object] = {"window": win, "methods": {}}
    kernel = np.ones(win) / win
    for m_name, mat in traces.items():
        mean_curve = np.mean(mat, axis=0)
        rolled = np.convolve(mean_curve, kernel, mode="valid")
        # Post-shock overshoot in [600:750], [1200:1350], [1800:1950]
        p1 = float(np.mean(mean_curve[600:750]))
        p2 = float(np.mean(mean_curve[1200:1350]))
        p3 = float(np.mean(mean_curve[1800:1950]))
        summary["methods"][m_name] = {
            "rolled": rolled.tolist(),
            "overall_miss": float(np.mean(mean_curve)),
            "post_drift_windows": [p1, p2, p3],
            "mean_audit_rate": float(np.mean(audit_counts[m_name])),
        }
    return summary


def run_exp4_economics_cv_and_impossibility() -> Dict:
    """Audit rate sweep, CV ablation, and numerical Theorem 2 impossibility."""
    T = 1500
    n_seeds = 10
    alpha = 0.10

    # Part A: Audit economics & CV ablation
    econ: Dict[str, Dict[str, Dict[str, float]]] = {}
    for variant, use_cv, mode in [
        ("No CV (IPW only)", False, "mode_a"),
        ("Mode A (Pre-exec CV)", True, "mode_a"),
        ("Mode B (Post-exec CV + Esc)", True, "mode_b"),
    ]:
        econ[variant] = {}
        for p_min in [0.02, 0.05, 0.10, 0.20]:
            miss_list, tok_list, var_list = [], [], []
            for s in range(n_seeds):
                env = MCPEnvironment(num_servers=15, tools_per_server=16, seed=1200 + s)
                cfg = RouterConfig(
                    alpha=alpha,
                    eta=max(0.008, 0.25 * p_min),
                    p_min=p_min,
                    mode=mode,
                    use_control_variate=use_cv,
                    escalate_on_miss_signal=(mode == "mode_b"),
                    k_sup=50,
                )
                router = CurveTrackedACIRouter(cfg, seed=s)
                ms, ts = [], []
                for _ in range(T):
                    q = env.sample_query()
                    res = router.step(
                        q.scores,
                        q.graph,
                        q.needed_mask,
                        agent_sim_fn=lambda exp, need, e=env: e.simulate_agent_execution(
                            exp, need, escape_hatch_prob=0.35 if mode == "mode_b" else 0.0
                        ),
                    )
                    ms.append(res.true_loss)
                    ts.append(res.amortized_tokens)
                miss_list.append(float(np.mean(ms)))
                tok_list.append(float(np.mean(ts)))
                var_list.append(float(np.mean(router.history_w_var)))
            econ[variant][f"{p_min:.2f}"] = {
                "mean_miss": float(np.mean(miss_list)),
                "p95_miss": float(np.percentile(miss_list, 95)),
                "std_miss": float(np.std(miss_list)),
                "net_tokens": float(np.mean(tok_list)),
                "mean_cond_var": float(np.mean(var_list)),
            }

    # Part B: Theorem 2 Two-World Impossibility demonstration
    # World 1: N={v1}, intrinsic LLM fail=0.30; World 2: N={v1,v2} w.p. 0.30, identical fail signal!
    two_worlds: Dict[str, Dict[str, float]] = {}
    g2 = ToolGraph(num_tools=2, edges=[], tool_tokens=np.array([100.0, 100.0]))
    s2 = np.array([0.9, 0.2])
    for policy_name, p_aud in [("Audit-Free (p=0)", 0.0), ("With Audits (p=0.05)", 0.05)]:
        two_worlds[policy_name] = {}
        for world in ("P1_no_missing_llm_err", "P2_missing_v2"):
            w_miss, w_fail_obs = [], []
            for seed in range(20):
                rng = np.random.default_rng(700 + seed)
                # Under p=0 we run a blind ACI updating on failure signal Z_t when tau_t > 0.2
                cfg = RouterConfig(alpha=0.05, eta=0.02, p_min=p_aud, mode="mode_b",
                                   use_control_variate=False, escalate_on_miss_signal=False, k_sup=2)
                router = CurveTrackedACIRouter(cfg, seed=seed)
                # Notice if p_aud == 0, an audit-free heuristic might try using Z_t as surrogate loss;
                # we also test pure blind CurveTrackedACIRouter (never audits -> climbs to tau=1).
                ms = []
                tau_heur = 0.5
                for _ in range(800):
                    if world == "P1_no_missing_llm_err":
                        n_mask = np.array([True, False])
                        llm_fail = bool(rng.random() < 0.30)
                    else:
                        need_v2 = bool(rng.random() < 0.30)
                        n_mask = np.array([True, need_v2])
                        llm_fail = need_v2
                    if p_aud == 0.0:
                        # Any zero-audit rule tries to save tokens when possible or cannot distinguish!
                        # Test threshold rule that assumes 30% fail is LLM error (keeps tau=0.5):
                        sel = candidate_set(s2, tau_heur)
                        ms.append(0.0 if np.all(sel[n_mask]) else 1.0)
                        w_fail_obs.append(1.0 if llm_fail else 0.0)
                    else:
                        res = router.step(s2, g2, n_mask)
                        ms.append(res.true_loss)
                        w_fail_obs.append(1.0 if llm_fail else 0.0)
                w_miss.append(float(np.mean(ms)))
            two_worlds[policy_name][world] = {
                "true_miss": float(np.mean(w_miss)),
                "observed_fail_rate": float(np.mean(w_fail_obs)),
            }

    return {"economics": econ, "impossibility": two_worlds}


def run_exp5_mondrian_rare_servers() -> Dict:
    """Skewed Zipf server traffic: global vs hierarchical per-server shifts."""
    T = 2500
    n_seeds = 10
    alpha = 0.10
    out: Dict[str, Dict[str, float]] = {}

    for use_mondrian in (False, True):
        name = "Hierarchical Mondrian" if use_mondrian else "Global Only"
        all_miss, rare_miss, worst_srv_miss, toks = [], [], [], []
        for s in range(n_seeds):
            env = MCPEnvironment(num_servers=15, tools_per_server=16, seed=1500 + s, skewed_servers=True)
            cfg = RouterConfig(
                alpha=alpha,
                eta=0.015,
                p_min=0.10,
                mode="mode_a",
                use_mondrian_servers=use_mondrian,
                mondrian_eta=0.025,
                mondrian_prior=12.0,
                mondrian_max_shift=0.30,
                k_sup=50,
            )
            router = CurveTrackedACIRouter(cfg, seed=s)
            srv_losses: Dict[int, List[float]] = {m: [] for m in range(15)}
            ms, ts = [], []
            for _ in range(T):
                q = env.sample_query()
                res = router.step(q.scores, q.graph, q.needed_mask)
                ms.append(res.true_loss)
                ts.append(res.amortized_tokens)
                srv_losses[q.primary_server].append(res.true_loss)
            all_miss.append(float(np.mean(ms)))
            toks.append(float(np.mean(ts)))
            rare_vals = [v for m in range(10, 15) for v in srv_losses[m]]
            rare_miss.append(float(np.mean(rare_vals)) if rare_vals else 0.0)
            per_srv = [float(np.mean(srv_losses[m])) for m in range(15) if len(srv_losses[m]) >= 10]
            worst_srv_miss.append(float(np.max(per_srv)))
        out[name] = {
            "marginal_miss": float(np.mean(all_miss)),
            "rare_server_miss": float(np.mean(rare_miss)),
            "worst_server_miss": float(np.mean(worst_srv_miss)),
            "net_tokens": float(np.mean(toks)),
        }
    return out


def make_figures(exp1: Dict, exp2: Dict, exp3: Dict, exp4: Dict, exp5: Dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})

    # Fig 1: Offline Validity & Graph-Invariance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    alphas = [0.02, 0.05, 0.10, 0.15, 0.20]
    for g_name, vals in exp1.items():
        ys = [vals[f"{a:.2f}"]["mean_miss"] for a in alphas]
        toks = [vals[f"{a:.2f}"]["mean_tokens"] for a in alphas]
        ax1.plot(alphas, ys, marker="o", linewidth=1.8, label=g_name)
        ax2.plot(ys, toks, marker="s", linewidth=1.8, label=g_name)
    ax1.plot([0, 0.22], [0, 0.22], "k--", linewidth=1.2, label="Target y = alpha")
    ax1.set_xlabel("Target risk alpha")
    ax1.set_ylabel("Empirical mean miss rate (200 splits)")
    ax1.set_title("Offline Validity Holds for ANY Graph G")
    ax1.legend(fontsize=8)
    ax2.set_xlabel("Empirical miss rate")
    ax2.set_ylabel("Prompt schema tokens")
    ax2.set_title("Bad Graph Costs Tokens, Never Coverage")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig1_validity_graph_invariance.png", dpi=180)
    plt.close(fig)

    # Fig 2: Pareto Frontier (Kill Check)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    b = exp2["baselines"]
    fk_pts = [(b[f"Fixed top-{k}"]["miss_rate"], b[f"Fixed top-{k}"]["net_tokens"]) for k in [3, 5, 10, 15, 20, 30, 50, 80, 120, 160, 200]]
    fk_pts.sort()
    ax1.plot([p[0] for p in fk_pts], [p[1] for p in fk_pts], "k--o", linewidth=1.8, label="Fixed top-k")

    tc_pts = [(b[f"Top-{k} + Closure (Uncal)"]["miss_rate"], b[f"Top-{k} + Closure (Uncal)"]["net_tokens"]) for k in [3, 5, 10, 15, 20, 30, 50, 80, 120]]
    tc_pts.sort()
    ax1.plot([p[0] for p in tc_pts], [p[1] for p in tc_pts], "gray", linestyle=":", marker="^", label="Top-k + Closure (Uncal)")

    ak = b["Adaptive-k (raw)"]
    akc = b["Adaptive-k + Closure"]
    ax1.scatter([ak["miss_rate"]], [ak["net_tokens"]], marker="D", s=70, color="purple", label="Adaptive-k")
    ax1.scatter([akc["miss_rate"]], [akc["net_tokens"]], marker="P", s=80, color="magenta", label="Adaptive-k + Closure")

    for name, style in [
        ("Conformal No-Closure", ("tab:orange", "-.", "v")),
        ("Pointwise IPW-ACI", ("tab:brown", ":", "x")),
        ("Ours (Mode A, p=5%)", ("tab:blue", "-", "o")),
        ("Ours (Mode B + Esc, p=5%)", ("tab:green", "-", "s")),
        ("Oracle Full-Info (p=100%)", ("black", "-", "*")),
    ]:
        pts = [
            (v["miss_rate"], v["net_tokens"], v["task_success"])
            for v in exp2["online"][name].values()
        ]
        pts.sort()
        c, ls, mk = style
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], color=c, linestyle=ls, marker=mk, linewidth=2.0, label=name)
        ax2.plot([p[1] for p in pts], [p[2] for p in pts], color=c, linestyle=ls, marker=mk, linewidth=2.0, label=name)

    fc = b["Full Context"]
    ax2.axhline(fc["task_success"], color="red", linestyle="--", label=f"Full Context ({fc['net_tokens']:.0f} tok)")
    ax2.plot([p[1] for p in fk_pts], [b[f"Fixed top-{k}"]["task_success"] for k in [200, 160, 120, 80, 50, 30, 20, 15, 10, 5, 3]][::-1], "k--o", alpha=0.6, label="Fixed top-k")
    ax1.set_xlabel("Chain Miss Rate")
    ax1.set_ylabel("Net Amortized Prompt Tokens (incl. Audits)")
    ax1.set_title("Kill-Check Pareto: Miss Rate vs Net Tokens")
    ax1.legend(fontsize=7.5)
    ax2.set_xlabel("Net Amortized Prompt Tokens")
    ax2.set_ylabel("End-to-End Task Success")
    ax2.set_title("Task Success vs Prompt Token Budget")
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig2_pareto_killcheck.png", dpi=180)
    plt.close(fig)

    # Fig 3: MCP-Drift Windowed Miss Rate
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    w = exp3["window"]
    for name, c in [
        ("Fixed Offline CRC", "tab:red"),
        ("Pointwise IPW-ACI", "tab:orange"),
        ("Curve-Tracked (No Trigger)", "tab:blue"),
        ("Ours (Curve + Hash Trigger)", "tab:green"),
    ]:
        y = exp3["methods"][name]["rolled"]
        xs = np.arange(w - 1, w - 1 + len(y))
        ax.plot(xs, y, label=name, color=c, linewidth=2.0)
    ax.axhline(0.10, color="k", linestyle="--", linewidth=1.2, label="Target alpha = 0.10")
    for shock_t, lbl in [(600, "Paraphrase"), (1200, "Confusables"), (1800, "Workload shift")]:
        ax.axvline(shock_t, color="gray", linestyle=":", linewidth=1.4)
        ax.text(shock_t + 15, ax.get_ylim()[1] * 0.88, lbl, fontsize=8.5, color="dimgray")
    ax.set_xlabel("Online Round t")
    ax.set_ylabel(f"Rolling {w}-Round Miss Rate")
    ax.set_title("MCP-Drift: Windowed Miss Rate Under Sequential Shocks")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig3_mcp_drift.png", dpi=180)
    plt.close(fig)

    # Fig 4: Audit Economics + Mondrian Rare Servers
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ps = [0.02, 0.05, 0.10, 0.20]
    for vname, c in [
        ("No CV (IPW only)", "tab:red"),
        ("Mode A (Pre-exec CV)", "tab:blue"),
        ("Mode B (Post-exec CV + Esc)", "tab:green"),
    ]:
        p95 = [exp4["economics"][vname][f"{p:.2f}"]["p95_miss"] - 0.10 for p in ps]
        ax1.plot(ps, p95, marker="o", linewidth=2.0, color=c, label=vname)
    ax1.axhline(0.0, color="k", linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Baseline Audit Rate p_min")
    ax1.set_ylabel("95th Pct Overshoot (miss - alpha)")
    ax1.set_title("Audit Economics & Control Variate Variance Reduction")
    ax1.legend(fontsize=8.5)

    cats = ["Marginal Miss", "Rare Servers\n(m=10..14)", "Worst Single\nServer"]
    g_vals = [exp5["Global Only"]["marginal_miss"], exp5["Global Only"]["rare_server_miss"], exp5["Global Only"]["worst_server_miss"]]
    m_vals = [exp5["Hierarchical Mondrian"]["marginal_miss"], exp5["Hierarchical Mondrian"]["rare_server_miss"], exp5["Hierarchical Mondrian"]["worst_server_miss"]]
    x = np.arange(len(cats))
    ax2.bar(x - 0.18, g_vals, width=0.35, label="Global Only", color="tab:orange")
    ax2.bar(x + 0.18, m_vals, width=0.35, label="Hierarchical Mondrian", color="tab:green")
    ax2.axhline(0.10, color="k", linestyle="--", linewidth=1.2, label="Target alpha = 0.10")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Miss Rate")
    ax2.set_title("Per-Server Parity Under Zipf Skewed Traffic")
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig4_economics_mondrian.png", dpi=180)
    plt.close(fig)


def print_killcheck_report(exp1: Dict, exp2: Dict, exp3: Dict, exp4: Dict, exp5: Dict) -> None:
    print("\n" + "=" * 72)
    print("WEEK-1 KILL-CHECK & VERIFICATION SCORECARD")
    print("=" * 72)

    print("\n[1] OFFLINE VALIDITY & GRAPH-INVARIANCE (alpha = 0.10, 200 splits)")
    for g_name, vals in exp1.items():
        v = vals["0.10"]
        print(f"  {g_name:24s} | mean_miss={v['mean_miss']:.4f} | p95={v['p95_miss']:.4f} | tokens={v['mean_tokens']:.0f}")

    print("\n[2] PARETO KILL-CHECK: OURS (INCL. AUDIT TOKENS) VS BEST FIXED-k")
    fk_list = [
        (k, exp2["baselines"][f"Fixed top-{k}"])
        for k in [3, 5, 10, 15, 20, 30, 50, 80, 120, 160, 200]
    ]
    fc = exp2["baselines"]["Full Context"]
    print(f"  Full Context: miss={fc['miss_rate']:.4f}, tokens={fc['net_tokens']:.0f}, success={fc['task_success']:.4f}")
    for alpha_s in ["0.05", "0.10", "0.15"]:
        for m_name in ["Ours (Mode A, p=5%)", "Ours (Mode B + Esc, p=5%)", "Pointwise IPW-ACI", "Conformal No-Closure"]:
            row = exp2["online"][m_name][alpha_s]
            # Find smallest Fixed-k with miss_rate <= row["miss_rate"] + 0.005 (fair equal-miss match)
            eligible = [(k, d) for k, d in fk_list if d["miss_rate"] <= row["miss_rate"] + 0.005]
            if eligible:
                best_k, best_fk = min(eligible, key=lambda item: item[1]["net_tokens"])
                savings = 100.0 * (1.0 - row["net_tokens"] / best_fk["net_tokens"])
                fk_str = f"top-{best_k} ({best_fk['net_tokens']:.0f} tok @ {best_fk['miss_rate']:.3f})"
            else:
                savings = float("nan")
                fk_str = "none"
            print(
                f"  alpha={alpha_s} {m_name:26s} | miss={row['miss_rate']:.4f} | net_tok={row['net_tokens']:.0f} "
                f"| succ={row['task_success']:.4f} | vs {fk_str} => {savings:+.1f}% net savings"
            )

    print("\n[3] MCP-DRIFT POST-SHOCK WINDOWS (target alpha = 0.10)")
    for m_name, d in exp3["methods"].items():
        w1, w2, w3 = d["post_drift_windows"]
        print(
            f"  {m_name:28s} | overall={d['overall_miss']:.4f} | post-shocks=[{w1:.3f}, {w2:.3f}, {w3:.3f}] "
            f"| audit_rate={d['mean_audit_rate']:.3f}"
        )

    print("\n[4] CONTROL VARIATE CONDITIONAL VARIANCE & IMPOSSIBILITY")
    for vname, d in exp4["economics"].items():
        r05 = d["0.05"]
        print(
            f"  p=0.05 {vname:28s} | mean_miss={r05['mean_miss']:.4f} | p95={r05['p95_miss']:.4f} "
            f"| cond_var={r05['mean_cond_var']:.3f} | net_tok={r05['net_tokens']:.0f}"
        )
    print("  Theorem 2 Impossibility check:")
    for pname, worlds in exp4["impossibility"].items():
        print(f"    {pname}: P1={worlds['P1_no_missing_llm_err']} | P2={worlds['P2_missing_v2']}")

    print("\n[5] PER-SERVER MONDRIAN PARITY (alpha = 0.10, Zipf skew)")
    for name, d in exp5.items():
        print(
            f"  {name:24s} | marginal={d['marginal_miss']:.4f} | rare_servers={d['rare_server_miss']:.4f} "
            f"| worst_server={d['worst_server_miss']:.4f} | net_tok={d['net_tokens']:.0f}"
        )


def main() -> None:
    t0 = time.time()
    print("Running Exp 1: Offline validity & graph invariance...", flush=True)
    exp1 = run_exp1_offline_validity_and_graph_invariance()
    print(f"  done ({time.time() - t0:.1f}s). Running Exp 2: Pareto kill-check...", flush=True)
    exp2 = run_exp2_pareto_killcheck()
    print(f"  done ({time.time() - t0:.1f}s). Running Exp 3: MCP-Drift...", flush=True)
    exp3 = run_exp3_mcp_drift()
    print(f"  done ({time.time() - t0:.1f}s). Running Exp 4: Economics & impossibility...", flush=True)
    exp4 = run_exp4_economics_cv_and_impossibility()
    print(f"  done ({time.time() - t0:.1f}s). Running Exp 5: Mondrian rare servers...", flush=True)
    exp5 = run_exp5_mondrian_rare_servers()

    make_figures(exp1, exp2, exp3, exp4, exp5)
    payload = {
        "exp1_offline_validity": exp1,
        "exp2_pareto": exp2,
        "exp3_drift": exp3,
        "exp4_economics_impossibility": exp4,
        "exp5_mondrian": exp5,
    }
    (RESULTS_DIR / "week1_summary.json").write_text(json.dumps(payload, indent=2))
    print_killcheck_report(exp1, exp2, exp3, exp4, exp5)
    print(f"\nCompleted in {time.time() - t0:.2f}s. Results & figures written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
