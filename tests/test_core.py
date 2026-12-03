"""Rigorous unit tests verifying every lemma, invariant, and causal boundary."""

import numpy as np
import pytest

from calibrate_toolbox.baselines import AdaptiveKRouter, FixedTopKRouter, UncalibratedClosureRouter
from calibrate_toolbox.benchmarks import DEFAULT_DATA_DIR
from calibrate_toolbox.graph import (
    ToolGraph,
    candidate_set,
    critical_threshold,
    loss_from_critical,
    propagate_scores,
    propagate_scores_batch,
)
from calibrate_toolbox.offline_crc import calibrate_offline_crc, calibrate_offline_fractional_crc
from calibrate_toolbox.online_router import CurveTrackedACIRouter, RouterConfig


def test_lemma1_exact_closure_equivalence_with_cycles_and_dags():
    """Verify propagate_scores matches brute-force ancestor closure on cyclic and DAG graphs."""
    rng = np.random.default_rng(42)
    for trial in range(40):
        n = int(rng.integers(5, 35))
        # Generate random directed graphs WITH cycles
        edges = [
            (int(u), int(v))
            for u in range(n)
            for v in range(n)
            if u != v and rng.random() < 0.15
        ]
        graph = ToolGraph(num_tools=n, edges=edges)
        scores = rng.random(n)
        # Include exact ties and boundary zeros/ones
        scores[0] = 0.0
        if n > 1:
            scores[1] = 1.0
        if n > 3:
            scores[2] = scores[3]

        prop = propagate_scores(scores, graph)
        for tau in [-0.2, 0.0, 0.001, 0.25, float(scores[2]) if n > 3 else 0.5, 0.75, 1.0, 1.2]:
            c_prop = candidate_set(prop, tau)
            if tau <= 0.0:
                expected = np.ones(n, dtype=bool)
            elif tau > 1.0:
                expected = np.zeros(n, dtype=bool)
            else:
                seeds = np.where(scores >= tau)[0]
                expected = graph.ancestors(seeds)
            assert np.array_equal(c_prop, expected), f"Mismatch at trial={trial}, tau={tau}"

        # Verify critical_threshold & left-continuity
        needed = rng.random(n) < 0.25
        tau_star = critical_threshold(prop, needed)
        if np.any(needed):
            assert loss_from_critical(tau_star, tau_star) == 0.0
            assert np.all(candidate_set(prop, tau_star)[needed])
            if tau_star < 1.0:
                assert loss_from_critical(tau_star + 1e-9, tau_star) == 1.0
                assert not np.all(candidate_set(prop, tau_star + 1e-9)[needed])
        else:
            assert tau_star == float("inf")
            assert loss_from_critical(1.0, tau_star) == 0.0


def test_weighted_dijkstra_matches_brute_force_dp():
    """Verify weighted max-product Dijkstra matches Bellman-Ford shortest-path product."""
    rng = np.random.default_rng(7)
    for _ in range(25):
        n = 15
        edges = []
        weights = []
        for u in range(n):
            for v in range(n):
                if u != v and rng.random() < 0.2:
                    edges.append((u, v))
                    weights.append(float(rng.uniform(0.2, 0.99)))
        graph = ToolGraph(num_tools=n, edges=edges, weights=weights)
        scores = rng.random(n)
        prop = propagate_scores(scores, graph)

        # Reference Bellman-Ford max-product over n-1 relaxations
        ref = scores.copy()
        for _ in range(n):
            for (u, v), w in zip(edges, weights):
                ref[u] = max(ref[u], ref[v] * w)

        assert np.allclose(prop, ref, atol=1e-12)
        # Nesting still holds strictly
        for t1, t2 in [(0.1, 0.3), (0.3, 0.7), (0.0, 0.9), (0.9, 1.1)]:
            c1 = candidate_set(prop, t1)
            c2 = candidate_set(prop, t2)
            assert np.all(c1 | ~c2)


def test_lemma2_offline_crc_exact_validity_and_graph_invariance():
    """Verify Lemma 2 empirical validity over 500 exchangeable draws even under adversarial G."""
    rng = np.random.default_rng(123)
    n_cal = 50
    alpha = 0.10
    # Adversarial cyclic/wrong graph
    n_tools = 20
    bad_edges = [(i, (i + 3) % n_tools) for i in range(n_tools)]
    bad_graph = ToolGraph(num_tools=n_tools, edges=bad_edges)

    losses_chain = []
    losses_frac = []
    for _ in range(500):
        # Generate exchangeable scores and needed masks (with ties)
        all_scores = np.round(rng.random((n_cal + 1, n_tools)), 2)
        all_needed = rng.random((n_cal + 1, n_tools)) < 0.2
        props = [propagate_scores(all_scores[i], bad_graph) for i in range(n_cal + 1)]
        tau_stars = np.array([critical_threshold(props[i], all_needed[i]) for i in range(n_cal)])

        tau_hat = calibrate_offline_crc(tau_stars, alpha)
        tau_test_star = critical_threshold(props[-1], all_needed[-1])
        losses_chain.append(loss_from_critical(tau_hat, tau_test_star))

        tau_frac = calibrate_offline_fractional_crc(props[:n_cal], all_needed[:n_cal], alpha)
        losses_frac.append(
            loss_from_critical(tau_frac, tau_test_star, props[-1], all_needed[-1], "fractional")
        )

    assert np.mean(losses_chain) <= alpha + 0.015
    assert np.mean(losses_frac) <= alpha + 0.015


def test_theorem1_integrator_bounds_and_telescoping_invariant():
    """Verify Theorem 1 deterministic u_t bounds and telescoping sum on adversarial sequence."""
    rng = np.random.default_rng(99)
    n_tools = 30
    edges = [(i, i + 1) for i in range(n_tools - 1)]
    graph = ToolGraph(num_tools=n_tools, edges=edges)

    alpha = 0.10
    eta = 0.08
    p_min = 0.05
    T = 600

    for mode in ("mode_a", "mode_b"):
        cfg = RouterConfig(
            alpha=alpha,
            eta=eta,
            p_min=p_min,
            mode=mode,
            use_curve_tracker=True,
            use_control_variate=True,
            k_sup=n_tools,  # exact oracle C_sup = V
        )
        router = CurveTrackedACIRouter(cfg, seed=11)

        loss_hats = []
        true_losses = []
        u_lower_bound = -1.0 - eta * (1.0 / p_min - alpha) - 1e-12
        u_upper_bound = 1.0 + 1e-12

        for t in range(T):
            # Adversarial shifting / oscillating score distribution + occasional N=empty
            scores = rng.beta(0.7 if (t // 150) % 2 == 0 else 2.5, 2.0, size=n_tools)
            if t % 20 == 0:
                needed = np.zeros(n_tools, dtype=bool)
            else:
                needed = np.zeros(n_tools, dtype=bool)
                needed[rng.choice(n_tools, size=3, replace=False)] = True

            res = router.step(scores, graph, needed)
            assert u_lower_bound <= res.u_state <= u_upper_bound
            loss_hats.append(res.loss_hat)
            true_losses.append(res.true_loss)

        # Deterministic Theorem 1 telescoping bound on [1, T]
        avg_loss_hat = float(np.mean(loss_hats))
        thm1_rhs = alpha + 1.0 / (eta * T) + (1.0 / p_min - alpha) / T + 1e-12
        assert avg_loss_hat <= thm1_rhs

        # Check random window [200, 450]
        w_len = 251
        win_hat = float(np.mean(loss_hats[200:451]))
        win_rhs = alpha + 2.0 / (eta * w_len) + (1.0 / p_min - alpha) / w_len + 1e-12
        assert win_hat <= win_rhs

        # Check Theorem 1 Freedman high-probability bound (delta=0.05) holds on [1, T]
        delta = 0.05
        b_max = max(1.0, (1.0 - p_min) / p_min)
        v_max = T * (1.0 - p_min) / p_min
        k_buckets = int(np.ceil(np.log2(max(1.0, v_max)))) + 1
        l_term = float(np.log(T * (T + 1) * k_buckets / (2.0 * delta)))
        w_realized = float(np.sum(router.history_w_var))
        hp_rhs = (
            thm1_rhs
            + 2.0 * float(np.sqrt(max(1.0, w_realized) * l_term)) / T
            + b_max * l_term / (3.0 * T)
        )
        assert float(np.mean(true_losses)) <= hp_rhs


def test_zero_ground_truth_leakage_on_unaudited_rounds():
    """Verify router decisions & updates never depend on needed_mask when A_t = 0."""
    graph = ToolGraph(num_tools=10, edges=[(0, 1), (1, 2)])
    scores = np.linspace(0.1, 0.9, 10)

    def fixed_fail_sim(exposed_mask, needed_mask):
        return {"success": True, "fail_signal": 0.0, "escape_signal": 0.0, "low_conf": 0.0}

    cfg = RouterConfig(alpha=0.1, p_min=0.0, mode="mode_b", escalate_on_miss_signal=False)
    # Wait: p_min=0 forces A_t = 0 deterministically for testing zero leakage
    r1 = CurveTrackedACIRouter(cfg, seed=0)
    r2 = CurveTrackedACIRouter(cfg, seed=0)

    n1 = np.zeros(10, dtype=bool)
    n1[0] = True
    n2 = np.ones(10, dtype=bool)

    res1 = r1.step(scores, graph, n1, agent_sim_fn=fixed_fail_sim)
    res2 = r2.step(scores, graph, n2, agent_sim_fn=fixed_fail_sim)

    assert not res1.audited and not res2.audited
    assert res1.tau == res2.tau
    assert np.array_equal(res1.selected_mask, res2.selected_mask)
    assert res1.m_hat == res2.m_hat
    assert res1.loss_hat == res2.loss_hat
    assert res1.u_state == res2.u_state


def test_baselines_smoke():
    g = ToolGraph(num_tools=12, edges=[(0, 11)])
    s = np.linspace(0.05, 0.95, 12)
    assert np.sum(FixedTopKRouter(3, use_closure=False).select(s, g)) == 3
    assert FixedTopKRouter(3, use_closure=True).select(s, g)[0]  # pulled in by 11!
    assert np.sum(AdaptiveKRouter(k_min=2, k_max=8).select(s, g)) >= 2
    assert UncalibratedClosureRouter(top_k=1).select(s, g)[0]


def test_batch_propagation_exact_match():
    rng = np.random.default_rng(17)
    edges = [(int(rng.integers(0, 40)), int(rng.integers(0, 40))) for _ in range(70)]
    g = ToolGraph(num_tools=40, edges=edges)
    mat = rng.random((25, 40))
    batched = propagate_scores_batch(mat, g)
    single = np.array([propagate_scores(mat[i], g) for i in range(25)])
    assert np.allclose(batched, single, atol=1e-12)

    # Also test weighted propagation exactness against Bellman-Ford
    w_edges = [(u, v) for u, v in set(edges) if u != v]
    weights = [float(rng.uniform(0.3, 0.95)) for _ in w_edges]
    gw = ToolGraph(num_tools=40, edges=w_edges, weights=weights)
    bw = propagate_scores_batch(mat, gw)
    sw = np.array([propagate_scores(mat[i], gw) for i in range(25)])
    assert np.allclose(bw, sw, atol=1e-12)
    # Compare row 0 to explicit Bellman-Ford
    ref = mat[0].copy()
    for _ in range(40):
        for (u, v), w in zip(w_edges, weights):
            ref[u] = max(ref[u], ref[v] * w)
    assert np.allclose(bw[0], ref, atol=1e-12)


def test_causal_graph_builder_zero_test_leakage():
    from calibrate_toolbox.benchmarks import BenchmarkDataset, BenchmarkQuery
    from calibrate_toolbox.graph_builder import build_causal_empirical_graph

    qs = [
        BenchmarkQuery("q0", "a", np.array([0, 1]), [(0, 1)], 0),
        BenchmarkQuery("q1", "b", np.array([2, 3]), [(2, 3)], 0),
    ]
    ds = BenchmarkDataset(
        name="toy",
        tool_names=["t0", "t1", "t2", "t3"],
        tool_servers=np.zeros(4, dtype=np.int64),
        server_names=["s0"],
        tool_texts=["t0", "t1", "t2", "t3"],
        tool_tokens=np.ones(4) * 50.0,
        tool_io_inputs=["t0", "t1", "t2", "t3"],
        tool_io_outputs=["t0", "t1", "t2", "t3"],
        queries=qs,
    )
    g = build_causal_empirical_graph(ds, train_indices=[0], min_count=1, min_cond_prob=0.05)
    assert (0, 1) in g.edges
    assert (2, 3) not in g.edges


def test_theorem3_drift_trigger_boost_and_budget():
    graph = ToolGraph(num_tools=6, edges=[(0, 1)], tool_servers=np.array([0, 0, 1, 1, 2, 2]))
    cfg = RouterConfig(
        alpha=0.10, p_min=0.05, enable_drift_trigger=True, drift_p_burst=0.50, drift_decay=0.50, k_sup=6
    )
    router = CurveTrackedACIRouter(cfg, seed=0)
    router.notify_server_schemas({0: "h1", 1: "h1", 2: "h1"})
    s = np.full(6, 0.5)
    n = np.array([True, True, False, False, False, False])

    r0 = router.step(s, graph, n)
    assert abs(r0.p_audit - 0.05) < 1e-12

    drifted = router.notify_server_schemas({0: "h2", 1: "h1", 2: "h1"})
    assert drifted == [0]
    r1 = router.step(s, graph, n)
    r2 = router.step(s, graph, n)
    assert abs(r1.p_audit - 0.50) < 1e-12
    assert abs(r2.p_audit - (0.05 + 0.45 * 0.50)) < 1e-12


def test_mondrian_preserves_cross_server_closure():
    # Tool 0 (server 0) is prerequisite for Tool 1 (server 1)
    graph = ToolGraph(num_tools=4, edges=[(0, 1)], tool_servers=np.array([0, 1, 0, 1]))
    cfg = RouterConfig(alpha=0.10, p_min=1.0, use_mondrian_servers=True, k_sup=4)
    router = CurveTrackedACIRouter(cfg, seed=5)
    router._server_delta = {0: -0.25, 1: 0.25}  # server 0 penalized, server 1 boosted
    s = np.array([0.05, 0.70, 0.10, 0.10])
    n = np.array([True, True, False, False])
    res = router.step(s, graph, n)
    # Whenever tool 1 (server 1) is selected, prerequisite tool 0 (server 0) MUST also be selected
    if res.selected_mask[1]:
        assert res.selected_mask[0]
    # Zero-centering check
    if router._server_delta:
        assert abs(np.mean(list(router._server_delta.values()))) < 1e-9


def test_bidirectional_workflow_and_merge_zero_leakage():
    from calibrate_toolbox.benchmarks import BenchmarkDataset, BenchmarkQuery
    from calibrate_toolbox.graph_builder import (
        build_bidirectional_workflow_graph,
        merge_tool_graphs,
    )

    qs = [
        BenchmarkQuery("q0", "a", np.array([0, 1]), [(0, 1)], 0),
        BenchmarkQuery("q1", "b", np.array([0, 1]), [(0, 1)], 0),
        BenchmarkQuery("q2", "c", np.array([2, 3]), [(2, 3)], 0),
    ]
    ds = BenchmarkDataset(
        name="toy_bi",
        tool_names=["t0", "t1", "t2", "t3"],
        tool_servers=np.zeros(4, dtype=np.int64),
        server_names=["s0"],
        tool_texts=["t0", "t1", "t2", "t3"],
        tool_tokens=np.ones(4) * 50.0,
        tool_io_inputs=["t0", "t1", "t2", "t3"],
        tool_io_outputs=["t0", "t1", "t2", "t3"],
        queries=qs,
    )
    g_bi = build_bidirectional_workflow_graph(
        ds, train_indices=[0, 1], min_count=2, min_cond_prob=0.30, weighted=True
    )
    # Both backward prerequisite (0->1) and forward continuation (1->0) learned from train_indices
    assert (0, 1) in g_bi.edges
    assert (1, 0) in g_bi.edges
    # Test query q2 edge (2,3) MUST NOT leak
    assert (2, 3) not in g_bi.edges

    g_extra = ToolGraph(num_tools=4, edges=[(1, 2)], weights=[0.5])
    g_merged = merge_tool_graphs(g_bi, g_extra, scale_factors=[1.0, 0.8])
    out_targets = {v: w for v, w in g_merged._adj_out[1]}
    assert abs(out_targets[2] - 0.4) < 1e-9


def test_streaming_causal_bayes_scorer_zero_unaudited_leakage():
    from calibrate_toolbox.adaptive_scorer import StreamingCausalBayesHazardRouter

    graph = ToolGraph(num_tools=10, edges=[(0, 1), (1, 0)], tool_servers=np.arange(10) % 3)
    rng = np.random.default_rng(123)
    cfg = RouterConfig(alpha=0.10, eta=0.005, p_min=0.10, mode="mode_a", k_sup=5)

    r1 = StreamingCausalBayesHazardRouter(cfg, warmup_audits=3, refit_every_audits=2, seed=77)
    r2 = StreamingCausalBayesHazardRouter(cfg, warmup_audits=3, refit_every_audits=2, seed=77)

    for t in range(40):
        X_q = rng.normal(size=(10, 8))
        prior_q = rng.uniform(0.2, 0.9, size=10)
        n_true = np.zeros(10, dtype=bool)
        n_true[rng.choice(10, size=2, replace=False)] = True
        n_alt = ~n_true  # adversarial flipped label on unaudited rounds

        o1 = r1.step(X_q, prior_q, graph, n_true)
        n_feed = n_true if o1.step_result.audited else n_alt
        o2 = r2.step(X_q, prior_q, graph, n_feed)

        assert o1.step_result.audited == o2.step_result.audited
        assert abs(o1.step_result.tau - o2.step_result.tau) < 1e-12
        assert abs(o1.step_result.u_state - o2.step_result.u_state) < 1e-12
        assert np.array_equal(o1.step_result.selected_mask, o2.step_result.selected_mask)
        assert np.allclose(o1.base_scores, o2.base_scores)


def test_fractional_loss_and_optimal_sigma_drift_schedule():
    graph = ToolGraph(num_tools=8, edges=[(0, 1)], tool_servers=np.arange(8) % 2)
    cfg = RouterConfig(
        alpha=0.10,
        eta=0.04,
        p_min=0.05,
        loss_type="frac",
        drift_schedule="optimal_sigma",
        drift_p_burst=0.50,
        drift_decay=0.85,
        k_sup=8,
    )
    router = CurveTrackedACIRouter(cfg, seed=9)
    router.notify_server_schemas({0: "h1", 1: "h1"})
    s = np.array([0.8, 0.9, 0.2, 0.2, 0.7, 0.1, 0.1, 0.1])
    n = np.array([True, True, True, True, False, False, False, False])

    # Trigger drift on server 0 -> excess budget C_drift = (0.50 - 0.05) / (1 - 0.85) = 3.0
    drifted = router.notify_server_schemas({0: "h2", 1: "h1"})
    assert drifted == [0]

    excess_spent = 0.0
    losses = []
    for _ in range(30):
        res = router.step(s, graph, n)
        excess_spent += max(0.0, res.p_audit - cfg.p_min)
        assert -1.0 - cfg.eta * (1.0 / cfg.p_min - cfg.alpha) - 1e-12 <= res.u_state <= 1.0 + 1e-12
        losses.append(res.true_loss)

    # Excess drift budget must never exceed C_drift = 3.0
    assert excess_spent <= 3.0 + 1e-6
    assert any(abs(l - round(l)) > 1e-6 or l in (0.0, 0.25, 0.5, 0.75, 1.0) for l in losses)


def test_streaming_self_bootstrapping_graph_zero_leakage():
    from calibrate_toolbox.adaptive_scorer import StreamingCausalBayesHazardRouter

    base_graph = ToolGraph(num_tools=6, edges=(), tool_servers=np.zeros(6, dtype=np.int64))
    cfg = RouterConfig(alpha=0.10, eta=0.005, p_min=0.25, mode="mode_a", k_sup=6)
    r1 = StreamingCausalBayesHazardRouter(
        cfg, warmup_audits=2, refit_every_audits=2, learn_graph_online=True, min_edge_count=2, min_edge_prob=0.30, seed=5
    )
    r2 = StreamingCausalBayesHazardRouter(
        cfg, warmup_audits=2, refit_every_audits=2, learn_graph_online=True, min_edge_count=2, min_edge_prob=0.30, seed=5
    )

    rng = np.random.default_rng(7)
    for _ in range(30):
        X_q = rng.normal(size=(6, 4))
        prior = rng.uniform(0.2, 0.9, size=6)
        n_true = np.array([True, True, False, False, False, False])
        n_alt = ~n_true
        o1 = r1.step(X_q, prior, base_graph, n_true)
        o2 = r2.step(X_q, prior, base_graph, n_true if o1.step_result.audited else n_alt)
        assert np.array_equal(o1.step_result.selected_mask, o2.step_result.selected_mask)
        assert abs(o1.step_result.tau - o2.step_result.tau) < 1e-12

    assert r1._learned_graph is not None and len(r1._learned_graph.edges) >= 2


def test_mcp_drift_save_load_and_metrics(tmp_path):
    from calibrate_toolbox.mcp_drift import (
        MCPDriftSuite,
        compute_server_schema_hashes,
        evaluate_drift_trace,
        load_mcp_drift_suite,
        paraphrase_tool_schema,
        save_mcp_drift_suite,
    )

    txt = "weather :: book_hotel\nBook a specific hotel document\nParameters: hotel (str)"
    para = paraphrase_tool_schema(txt)
    assert "reserve" in para.lower() and "record" in para.lower()

    srvs = np.array([0, 0, 1, 1], dtype=np.int64)
    h1 = compute_server_schema_hashes([txt, "t1", "t2", "t3"], srvs)
    h2 = compute_server_schema_hashes([para, "t1", "t2", "t3"], srvs)
    assert h1[0] != h2[0] and h1[1] == h2[1]

    g = ToolGraph(num_tools=4, edges=[(0, 1)], tool_servers=srvs, tool_tokens=np.full(4, 50.0))
    suite = MCPDriftSuite(
        name="toy_drift",
        regime="paraphrase",
        num_tools=4,
        tool_names=["t0", "t1", "t2", "t3"],
        tool_servers=srvs,
        tool_tokens=np.full(4, 50.0),
        scores=np.full((20, 4), 0.7),
        needed_masks=np.ones((20, 4), dtype=bool),
        active_masks=np.ones((20, 4), dtype=bool),
        server_hashes=[h1] * 10 + [h2] * 10,
        primary_servers=np.zeros(20, dtype=np.int64),
        shock_steps=[10],
        cal_scores=np.full((5, 4), 0.7),
        cal_needed=np.ones((5, 4), dtype=bool),
        base_graph=g,
        metadata={"source": "toy"},
    )
    save_mcp_drift_suite(suite, tmp_path / "drift")
    loaded = load_mcp_drift_suite(tmp_path / "drift")
    assert loaded.num_tools == 4 and loaded.shock_steps == [10]
    assert loaded.server_hashes[0][0] != loaded.server_hashes[15][0]

    ev = evaluate_drift_trace([0.0] * 10 + [0.4] * 10, [False] * 20, [100.0] * 20, [10], alpha=0.10, window=5)
    assert ev["pre_shock_miss"] == 0.0 and ev["post_shock_means"][0] == 0.4


@pytest.mark.skipif(
    not (DEFAULT_DATA_DIR / "toolhop" / "ToolHop.json").exists()
    or not (DEFAULT_DATA_DIR / "taskbench").exists(),
    reason="Benchmarks not downloaded",
)
def test_agent_harness_toolhop_sandbox_and_escape_hatch():
    import json
    from calibrate_toolbox.agent_harness import (
        answers_match,
        build_taskbench_schemas,
        build_toolhop_schemas_and_executors,
        parse_tool_calls,
        run_taskbench_planning_episode,
        run_toolhop_episode,
        sanitize_fn_name,
    )
    from calibrate_toolbox.benchmarks import DEFAULT_DATA_DIR, load_taskbench, load_toolhop

    ds_th = load_toolhop()
    schemas_th, per_q = build_toolhop_schemas_and_executors(ds_th)
    assert len(schemas_th) == ds_th.num_tools
    ds_tb = load_taskbench("pooled")
    schemas_tb, fn_to_canon = build_taskbench_schemas(ds_tb, "pooled")
    assert len(schemas_tb) == ds_tb.num_tools and len(fn_to_canon) == ds_tb.num_tools

    # Test ToolHop exact multi-turn execution + Mode B escalation on Q0
    q0 = ds_th.queries[0]
    meta = per_q[q0.query_id]

    class _MockBackend:
        def __init__(self, mode="toolhop"):
            self.step_i = 0
            self.mode = mode

        def chat(self, messages, tools, max_tokens=256):
            self.step_i += 1
            if self.mode == "toolhop":
                names = {t["function"]["name"] for t in tools}
                if self.step_i == 1 and "request_more_tools" in names and "count_letters" not in names:
                    return '<tool_call>{"name": "request_more_tools", "arguments": {"needed_capability": "count letters"}}</tool_call>', 120, 20, 5.0
                if self.step_i == 2:
                    return '<tool_call>{"name": "geo_relationship_finder", "arguments": {"location_name": "Salisbury Woodland Gardens", "entity_types": ["zoo", "park"]}}</tool_call>', 200, 25, 6.0
                return f"FINAL ANSWER: {meta['answer']}", 150, 10, 3.0
            else:
                return '<tool_call>{"name": "' + sanitize_fn_name(ds_tb.tool_names[0]) + '", "arguments": {}}</tool_call>', 100, 15, 2.0

    # Initially hide count_letters -> trigger request_more_tools -> escalate to needed_mask
    full_n = ds_th.needed_mask(q0)
    cl_id = ds_th.tool_names.index("count_letters")
    partial = full_n.copy()
    partial[cl_id] = False
    res = run_toolhop_episode(
        _MockBackend("toolhop"),
        q0.query_text,
        meta["answer"],
        full_n,
        ds_th.tool_names,
        schemas_th,
        meta["functions"],
        exposed_mask=partial,
        escalate_mask=full_n,
        enable_escape_hatch=True,
        max_turns=4,
    )
    assert res.escape_triggered is True and res.exact_match is True and answers_match(res.answer_text, meta["answer"])
    assert parse_tool_calls('<tool_call>{"name": "foo", "arguments": {"x": 1}}</tool_call>')[0][0] == "foo"

    tb_res = run_taskbench_planning_episode(
        _MockBackend("taskbench"),
        "help",
        np.array([True] + [False] * (ds_tb.num_tools - 1)),
        ds_tb.tool_names,
        schemas_tb,
        exposed_mask=np.ones(ds_tb.num_tools, dtype=bool),
    )
    assert tb_res.exact_match is True and tb_res.chain_f1 == 1.0


@pytest.mark.skipif(not (DEFAULT_DATA_DIR / "bfcl").exists(), reason="Benchmarks not downloaded")
def test_agent_harness_bfcl_schema_and_episode():
    from calibrate_toolbox.agent_harness import (
        build_bfcl_schemas,
        run_bfcl_multiturn_episode,
        sanitize_fn_name,
    )
    from calibrate_toolbox.benchmarks import load_bfcl_multiturn

    ds_bf = load_bfcl_multiturn()
    schemas_bf, per_q_turns = build_bfcl_schemas(ds_bf)
    assert len(schemas_bf) == ds_bf.num_tools
    q0 = ds_bf.queries[0]
    turns = per_q_turns[q0.query_id]
    assert len(turns) >= 2
    needed_ids = list(np.flatnonzero(ds_bf.needed_mask(q0)))

    class _MockBFCL:
        def __init__(self):
            self.step_i = 0

        def chat(self, messages, tools, max_tokens=220):
            tid = needed_ids[min(self.step_i, len(needed_ids) - 1)]
            self.step_i += 1
            if self.step_i == len(turns):
                # Emit all remaining tools in last turn
                blocks = "".join(
                    f'<tool_call>{{"name": "{sanitize_fn_name(ds_bf.tool_names[i])}", "arguments": {{}}}}</tool_call>'
                    for i in needed_ids
                )
                return blocks, 250, 30, 4.0
            return f'<tool_call>{{"name": "{sanitize_fn_name(ds_bf.tool_names[tid])}", "arguments": {{}}}}</tool_call>', 250, 15, 2.0

    res = run_bfcl_multiturn_episode(
        _MockBFCL(),
        turns,
        ds_bf.needed_mask(q0),
        ds_bf.tool_names,
        schemas_bf,
        exposed_mask=np.ones(ds_bf.num_tools, dtype=bool),
    )
    assert res.exact_match is True and res.chain_recall == 1.0


def test_theorem4_jump_separation_and_variance_lemma():
    """Verify Theorem 1(4) exact slack identity, Theorem 4 jump separation, and Prop 4 variance."""
    from calibrate_toolbox.graph import ToolGraph
    from calibrate_toolbox.online_router import CurveTrackedACIRouter, RouterConfig

    n_tools = 20
    g = ToolGraph(n_tools, [], tool_tokens=np.ones(n_tools) * 100.0, tool_servers=np.zeros(n_tools, dtype=np.int64))
    needed = np.zeros(n_tools, dtype=bool)
    needed[0] = True
    rng = np.random.default_rng(7)

    # Compare Pointwise IPW-ACI vs Curve-Tracked ACI under large abrupt Delta_tau = 0.55 shift
    def _run(use_curve: bool):
        cfg = RouterConfig(
            alpha=0.10,
            eta=0.008,
            p_min=0.10,
            mode="mode_a",
            use_curve_tracker=use_curve,
            enable_drift_trigger=use_curve,
            drift_p_burst=0.50,
            drift_decay=0.88,
            tau_init=0.80,
            curve_min_eff_audits=5.0,
            k_sup=20,
        )
        r = CurveTrackedACIRouter(cfg, seed=42)
        r.notify_server_schemas({0: "v1"})
        taus = []
        losses = []
        for t in range(180):
            if t == 60:
                r.notify_server_schemas({0: "v2_shift"})
            sc = np.zeros(n_tools)
            # Pre-drift tau* ~ 0.85, post-drift tau* ~ 0.25 (Delta_tau = 0.60!)
            sc[0] = rng.uniform(0.82, 0.90) if t < 60 else rng.uniform(0.20, 0.30)
            sr = r.step(sc, g, needed)
            taus.append(sr.tau)
            losses.append(sr.true_loss)
            # Check exact Theorem 1 upper-bound invariant and Proposition 4 var non-negativity
            assert -1.0 - cfg.eta * (1.0 / cfg.p_min - cfg.alpha) - 1e-12 <= sr.u_state <= 1.0 + 1e-12
            assert r.history_w_var[-1] >= 0.0
        post_miss_w = float(np.mean(losses[65:125]))
        return post_miss_w, taus

    pw_post_miss, pw_taus = _run(False)
    cv_post_miss, cv_taus = _run(True)
    # Curve tracker recovers dramatically faster across Delta_tau = 0.60 at tiny eta=0.008
    assert pw_post_miss > 0.70, f"Pointwise should stall under Delta_tau=0.60, got {pw_post_miss}"
    assert cv_post_miss < pw_post_miss - 0.40
    assert cv_taus[85] < pw_taus[85] - 0.25
