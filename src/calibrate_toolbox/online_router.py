"""Curve-Tracked ACI router under censored audits (Theorems 1 and 3 + Section 7)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph import ToolGraph, candidate_set, critical_threshold, loss_from_critical, propagate_scores


@dataclass
class RouterConfig:
    alpha: float = 0.10
    eta: float = 0.05
    p_min: float = 0.05
    mode: str = "mode_b"  # "mode_a" (pre-exec only) or "mode_b" (two-stage shadow/escalation)
    use_curve_tracker: bool = True  # True: Curve-Tracked ACI; False: Pointwise IPW-ACI ablation
    use_control_variate: bool = True
    use_closure: bool = True
    use_mondrian_servers: bool = False
    curve_decay: float = 0.997
    curve_min_eff_audits: float = 6.0
    tau_init: float = 0.5
    k_sup: int = 50
    loss_type: str = "chain"  # "chain" (0-1 any-miss) or "frac" (fraction of needed tools missed)
    # Event-triggered drift auditing
    enable_drift_trigger: bool = True
    drift_p_burst: float = 0.50
    drift_decay: float = 0.85
    drift_schedule: str = "exponential"  # "exponential" or "optimal_sigma" (Theorem 3)
    drift_sigma_gain: float = 0.25
    # Escalation / escape hatch (Mode B)
    escalate_on_miss_signal: bool = True
    # Mondrian per-server score shift parameters
    mondrian_eta: float = 0.03
    mondrian_prior: float = 20.0
    mondrian_max_shift: float = 0.25
    # Online logistic predictor learning rate & ridge regularization
    cv_lr: float = 0.05
    cv_l2: float = 0.05


@dataclass
class StepResult:
    round_idx: int
    tau: float
    tau_curve: float
    u_state: float
    p_audit: float
    audited: bool
    escalated: bool
    m_hat: float
    loss_hat: float
    true_loss: float
    aud_loss: float
    ref_miss: float
    selected_mask: np.ndarray
    aud_mask: np.ndarray
    selected_tokens: float
    amortized_tokens: float
    task_success: bool


class _OnlineLogisticPredictor:
    """Lightweight online SGD logistic predictor clipped safely to [0, 1]."""

    def __init__(
        self,
        dim: int,
        lr: float = 0.20,
        l2: float = 5e-3,
        prior_prob: float = 0.10,
        prior_w: Optional[np.ndarray] = None,
    ) -> None:
        if prior_w is not None:
            self.prior_w = np.asarray(prior_w, dtype=np.float64).copy()
        else:
            self.prior_w = np.zeros(dim, dtype=np.float64)
            p_clip = float(np.clip(prior_prob, 1e-4, 1.0 - 1e-4))
            self.prior_w[0] = float(np.log(p_clip / (1.0 - p_clip)))
        self.w = self.prior_w.copy()
        self.lr = lr
        self.l2 = l2
        self.updates = 0

    def predict(self, x: np.ndarray) -> float:
        z = float(np.dot(self.w, x))
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + float(np.exp(-z)))

    def update(self, x: np.ndarray, y: float, weight: float = 1.0) -> None:
        p = self.predict(x)
        grad = (p - y) * x * weight + self.l2 * (self.w - self.prior_w)
        step = self.lr / (1.0 + 0.01 * self.updates) ** 0.5
        self.w -= step * grad
        self.updates += 1


class CurveTrackedACIRouter:
    """Online risk-controlled router with Curve-Tracked ACI and censored audits."""

    def __init__(self, config: RouterConfig, seed: int = 0) -> None:
        self.cfg = config
        self.rng = np.random.default_rng(seed)

        self.u: float = 0.0
        self.t: int = 0
        self.audit_records: List[Tuple[int, float, float, Optional[np.ndarray]]] = []
        self._rec_t: List[int] = []
        self._rec_tau: List[float] = []
        self._rec_w: List[float] = []
        # Atom storage for exact fractional curve (equal to scalar records for "chain")
        self._atom_t: List[int] = []
        self._atom_tau: List[float] = []
        self._atom_w: List[float] = []
        # (round_idx, tau_star, ipw_weight, servers_touched_in_N)

        # Drift trigger state: per-server schema hashes & excess burst probability / Theorem 3 budget
        self._server_hashes: Dict[int, str] = {}
        self._server_burst: Dict[int, float] = {}
        self._server_budget: Dict[int, float] = {}
        self._server_sigma: Dict[int, float] = {}
        self._global_burst: float = 0.0
        self._global_budget: float = 0.0
        self._global_sigma: float = 0.35

        # Hierarchical per-server shifts delta^(m) and counts
        self._server_delta: Dict[int, float] = {}
        self._server_counts: Dict[int, float] = {}

        # Control variate online predictors:
        # Mode A uses monotone weighted curve-audit risk estimate _curve_risk_est(tau_t)
        # Mode B features (5): [1, logit(m_curve), z_fail, z_missing_signal, z_low_conf]
        self._pred_a = _OnlineLogisticPredictor(
            dim=7, lr=max(config.cv_lr, 0.20), l2=min(config.cv_l2, 0.01), prior_prob=config.alpha
        )
        self._pred_b = _OnlineLogisticPredictor(
            dim=5,
            lr=max(config.cv_lr, 0.20),
            l2=max(min(config.cv_l2, 0.05), 0.02),
            prior_w=np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        )

        # Diagnostic traces for exact theorem checks
        self.history_u: List[float] = []
        self.history_w_var: List[float] = []

    def notify_server_schemas(self, server_hashes: Dict[int, str]) -> List[int]:
        """Detect free MCP schema-hash drift and trigger audit boosts / curve decay."""
        drifted: List[int] = []
        for sid, h in server_hashes.items():
            prev = self._server_hashes.get(sid)
            if prev is not None and prev != h:
                drifted.append(sid)
            self._server_hashes[sid] = h

        if drifted and self.cfg.enable_drift_trigger:
            delta_burst = max(0.0, self.cfg.drift_p_burst - self.cfg.p_min)
            c_event = delta_burst / max(1e-6, 1.0 - self.cfg.drift_decay)
            for sid in drifted:
                self._server_burst[sid] = max(self._server_burst.get(sid, 0.0), delta_burst)
                self._server_budget[sid] = max(self._server_budget.get(sid, 0.0), c_event)
                self._server_sigma[sid] = 0.50
            self._global_burst = max(self._global_burst, delta_burst)
            self._global_budget = max(self._global_budget, c_event)
            self._global_sigma = 0.50
            # Downweight pre-drift curve records so hat_tau_curve adapts immediately
            decayed: List[Tuple[int, float, float, Optional[np.ndarray]]] = []
            new_w: List[float] = []
            for idx, (r_idx, tau_s, w_s, srvs) in enumerate(self.audit_records):
                factor = 0.45 if (srvs is not None and any(int(m) in drifted for m in srvs)) else 0.85
                nw = w_s * factor
                decayed.append((r_idx, tau_s, nw, srvs))
                new_w.append(nw)
            self.audit_records = decayed
            self._rec_w = new_w
            # Sync fractional atom weights too
            if self._atom_t:
                rec_map = {r_i: (0.45 if (srvs is not None and any(int(m) in drifted for m in srvs)) else 0.85) for (r_i, _, _, srvs) in decayed}
                self._atom_w = [aw * rec_map.get(rt, 0.85) for rt, aw in zip(self._atom_t, self._atom_w)]
        return drifted

    def _compute_tau_curve(self) -> float:
        use_frac = self.cfg.loss_type == "frac" and bool(self._atom_tau)
        tau_list = self._atom_tau if use_frac else self._rec_tau
        if not self.cfg.use_curve_tracker or not tau_list:
            return float(np.clip(self.cfg.tau_init, 0.0, 1.0))

        taus = np.clip(np.asarray(tau_list, dtype=np.float64), 0.0, 1.0)
        ts = np.asarray(self._atom_t if use_frac else self._rec_t, dtype=np.float64)
        base_w = np.asarray(self._atom_w if use_frac else self._rec_w, dtype=np.float64)
        weights = base_w * (self.cfg.curve_decay ** (self.t - ts))

        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            return float(np.clip(self.cfg.tau_init, 0.0, 1.0))

        # Query-level effective sample size
        q_w = np.asarray(self._rec_w, dtype=np.float64) * (
            self.cfg.curve_decay ** (self.t - np.asarray(self._rec_t, dtype=np.float64))
        )
        q_sum = float(np.sum(q_w))
        n_eff = (q_sum ** 2) / max(1e-12, float(np.sum(q_w ** 2)))
        alpha_eff = self.cfg.alpha

        order = np.argsort(taus, kind="mergesort")
        sorted_taus = taus[order]
        sorted_w = weights[order]

        is_first = np.empty(len(sorted_taus), dtype=bool)
        is_first[0] = True
        is_first[1:] = sorted_taus[1:] != sorted_taus[:-1]
        cum_before = np.empty(len(sorted_taus), dtype=np.float64)
        cum_before[0] = 0.0
        if len(sorted_taus) > 1:
            cum_before[1:] = np.cumsum(sorted_w[:-1])
        w_ref = float(np.sum(q_w ** 2) / max(1e-12, q_sum))
        valid = is_first & (((cum_before + w_ref) / (w_sum + w_ref)) <= alpha_eff + 1e-12)
        if np.any(valid):
            q_tau = float(sorted_taus[valid][-1])
        else:
            q_tau = float(sorted_taus[0])
        blend = min(1.0, n_eff / max(1.0, self.cfg.curve_min_eff_audits))
        best_tau = (1.0 - blend) * self.cfg.tau_init + blend * q_tau
        return float(np.clip(best_tau, 0.0, 1.0))

    def _curve_risk_est(self, tau_t: float) -> float:
        """Monotone F_{t-1}-measurable empirical curve risk estimate for control variate."""
        if tau_t <= 0.0:
            return 0.0
        if tau_t > 1.0:
            return 1.0
        use_frac = self.cfg.loss_type == "frac" and bool(self._atom_tau)
        tau_list = self._atom_tau if use_frac else self._rec_tau
        if not tau_list:
            return float(self.cfg.alpha)
        taus = np.asarray(tau_list, dtype=np.float64)
        ts = np.asarray(self._atom_t if use_frac else self._rec_t, dtype=np.float64)
        base_w = np.asarray(self._atom_w if use_frac else self._rec_w, dtype=np.float64)
        w = base_w * (self.cfg.curve_decay ** (self.t - ts))
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            return float(self.cfg.alpha)
        emp = float(np.sum(w[taus < tau_t]))
        prior_w = 2.0
        return float((emp + prior_w * self.cfg.alpha) / (w_sum + prior_w))

    def _effective_scores(self, base_scores: np.ndarray, graph: ToolGraph) -> np.ndarray:
        s = np.clip(np.asarray(base_scores, dtype=np.float64), 0.0, 1.0)
        if self.cfg.use_mondrian_servers and self._server_delta:
            shifts = np.array(
                [self._server_delta.get(int(m), 0.0) for m in graph.tool_servers],
                dtype=np.float64,
            )
            s = np.clip(s + shifts, 0.0, 1.0)
        if self.cfg.use_closure:
            return propagate_scores(s, graph)
        return s

    @staticmethod
    def _pre_features(prop_scores: np.ndarray, tau: float) -> np.ndarray:
        desc = np.sort(prop_scores)[::-1]
        top1 = float(desc[0]) if len(desc) >= 1 else 0.0
        top3 = float(desc[2]) if len(desc) >= 3 else (float(desc[-1]) if len(desc) else 0.0)
        top5 = float(desc[4]) if len(desc) >= 5 else (float(desc[-1]) if len(desc) else 0.0)
        mean10 = float(np.mean(desc[: min(10, len(desc))])) if len(desc) else 0.0
        frac_in = float(np.mean(prop_scores >= tau)) if len(prop_scores) else 0.0
        return np.array([1.0, float(np.clip(tau, 0.0, 1.0)), top1, top3, top5, mean10, frac_in])

    def step(
        self,
        base_scores: np.ndarray,
        graph: ToolGraph,
        needed_mask: np.ndarray,
        agent_sim_fn=None,
    ) -> StepResult:
        """Execute one online round with censored audit and update state.

        `agent_sim_fn(exposed_mask, needed_mask)` (optional) simulates runtime telemetry
        and task success: returns dict with keys `success`, `fail_signal`,
        `escape_signal`, `low_conf`, `used_mask` (for bounded superset).
        """
        self.t += 1
        prop_scores = self._effective_scores(base_scores, graph)

        tau_curve = self._compute_tau_curve()
        tau_t = tau_curve + self.u
        selected_mask = candidate_set(prop_scores, tau_t)

        # Construct C_aud = C_sup union C_tau
        k_sup = min(self.cfg.k_sup, graph.num_tools)
        if k_sup >= graph.num_tools:
            sup_mask = np.ones(graph.num_tools, dtype=bool)
        else:
            top_idx = np.argpartition(base_scores, -k_sup)[-k_sup:]
            if self.cfg.use_closure:
                sup_mask = graph.ancestors(top_idx)
            else:
                sup_mask = np.zeros(graph.num_tools, dtype=bool)
                sup_mask[top_idx] = True
        aud_mask = sup_mask | selected_mask

        # Pre-execution features & Mode A monotone empirical curve risk predictor
        x_pre = self._pre_features(prop_scores, tau_t)
        m_curve = self._curve_risk_est(tau_t)
        if self.cfg.use_control_variate and self.cfg.mode == "mode_a":
            m_hat_pre = m_curve
        else:
            m_hat_pre = 0.0

        # Server-touching drift boost (exponential decay vs Theorem 3 sigma_t-proportional schedule)
        touched_servers = set(int(m) for m in graph.tool_servers[sup_mask | selected_mask])
        if self.cfg.drift_schedule == "optimal_sigma":
            avail_b = self._global_budget
            max_sig = self._global_sigma
            for sid in touched_servers:
                avail_b = max(avail_b, self._server_budget.get(sid, 0.0))
                max_sig = max(max_sig, self._server_sigma.get(sid, 0.0))
            max_cap = max(0.0, self.cfg.drift_p_burst - self.cfg.p_min)
            if avail_b > 1e-4:
                raw_b = self.cfg.drift_sigma_gain * max_sig * max(1.0, avail_b)
                burst_p = float(min(max_cap, avail_b, raw_b))
            else:
                burst_p = 0.0
            # Spend allocated excess budget cleanly from remaining pool
            if self._global_budget > 0.0:
                self._global_budget = max(0.0, self._global_budget - burst_p)
            for sid in list(self._server_budget.keys()):
                if sid in touched_servers or burst_p == 0.0:
                    self._server_budget[sid] = max(0.0, self._server_budget[sid] - burst_p)
                if self._server_budget[sid] < 1e-4:
                    del self._server_budget[sid]
            steady_sig = float(np.sqrt(max(1e-4, self.cfg.alpha * (1.0 - self.cfg.alpha))))
            self._global_sigma = 0.96 * self._global_sigma + 0.04 * steady_sig
            for sid in list(self._server_sigma.keys()):
                self._server_sigma[sid] = 0.96 * self._server_sigma[sid] + 0.04 * steady_sig
        else:
            burst_p = self._global_burst
            for sid in touched_servers:
                burst_p = max(burst_p, self._server_burst.get(sid, 0.0))
            if self._global_burst > 0.0:
                self._global_burst *= self.cfg.drift_decay
                if self._global_burst < 1e-4:
                    self._global_burst = 0.0
            for sid in list(self._server_burst.keys()):
                self._server_burst[sid] *= self.cfg.drift_decay
                if self._server_burst[sid] < 1e-4:
                    del self._server_burst[sid]

        if self.cfg.mode == "mode_a":
            p_base = float(np.clip(self.cfg.p_min + burst_p, self.cfg.p_min, 1.0))
            p_t = p_base
            audited = bool(self.rng.random() < p_t)
            escalated = False
            m_hat = m_hat_pre

            if agent_sim_fn is not None:
                exec_mask = aud_mask if audited else selected_mask
                sim_out = agent_sim_fn(exec_mask, needed_mask)
                task_success = bool(sim_out["success"])
                observed_n = sim_out.get("used_mask", needed_mask & exec_mask)
            else:
                task_success = bool(np.all(selected_mask[needed_mask]))
                observed_n = needed_mask & aud_mask

            selected_tokens = float(np.sum(graph.tool_tokens[selected_mask]))
            aud_tokens = float(np.sum(graph.tool_tokens[aud_mask]))
            amortized_tokens = aud_tokens if audited else selected_tokens
        else:
            # Mode B: execute C_tau first, observe Z_t, then decide audit / escalation
            if agent_sim_fn is not None:
                sim_phase1 = agent_sim_fn(selected_mask, needed_mask)
            else:
                miss_now = not bool(np.all(selected_mask[needed_mask]))
                sim_phase1 = {
                    "success": not miss_now,
                    "fail_signal": float(miss_now),
                    "escape_signal": 0.0,
                    "low_conf": float(miss_now),
                }

            z_fail = float(sim_phase1.get("fail_signal", 0.0))
            z_esc = float(sim_phase1.get("escape_signal", 0.0))
            z_low = float(sim_phase1.get("low_conf", 0.0))
            mc_clip = float(np.clip(m_curve, 1e-4, 1.0 - 1e-4))
            logit_mc = float(np.log(mc_clip / (1.0 - mc_clip)))
            x_post = np.array([1.0, logit_mc, z_fail, z_esc, z_low], dtype=np.float64)

            if self.cfg.use_control_variate:
                if tau_t <= 0.0:
                    m_hat = 0.0
                else:
                    m_hat = self._pred_b.predict(x_post)
            else:
                m_hat = 0.0

            p_base = float(np.clip(self.cfg.p_min + burst_p, self.cfg.p_min, 1.0))
            escalated = bool(self.cfg.escalate_on_miss_signal and z_esc > 0.5)
            if escalated:
                p_t = 1.0
                audited = True
            else:
                p_t = p_base
                audited = bool(self.rng.random() < p_t)

            selected_tokens = float(np.sum(graph.tool_tokens[selected_mask]))
            aud_tokens = float(np.sum(graph.tool_tokens[aud_mask]))

            if audited:
                if agent_sim_fn is not None:
                    sim_phase2 = agent_sim_fn(aud_mask, needed_mask)
                    task_success = bool(sim_phase2["success"])
                    observed_n = sim_phase2.get("used_mask", needed_mask & aud_mask)
                else:
                    task_success = bool(np.all(aud_mask[needed_mask]))
                    observed_n = needed_mask & aud_mask
                amortized_tokens = selected_tokens + aud_tokens
            else:
                task_success = bool(sim_phase1["success"])
                observed_n = np.zeros(graph.num_tools, dtype=bool)
                amortized_tokens = selected_tokens

        # True and audited counterfactual losses (0-1 chain or fractional miss)
        tau_star_true = critical_threshold(prop_scores, needed_mask)
        if self.cfg.loss_type == "frac":
            true_loss = (
                0.0
                if not np.any(needed_mask)
                else float(np.mean(tau_t > np.clip(prop_scores[needed_mask], 0.0, 1.0)))
            )
        else:
            true_loss = loss_from_critical(tau_t, tau_star_true)

        if audited:
            tau_star_aud = critical_threshold(prop_scores, observed_n)
            if self.cfg.loss_type == "frac":
                aud_loss = (
                    0.0
                    if not np.any(observed_n)
                    else float(np.mean(tau_t > np.clip(prop_scores[observed_n], 0.0, 1.0)))
                )
            else:
                aud_loss = loss_from_critical(tau_t, tau_star_aud)
            ref_miss = 0.0 if np.all(observed_n | ~needed_mask) else 1.0
        else:
            tau_star_aud = float("nan")
            aud_loss = true_loss
            ref_miss = 0.0

        # Doubly-Robust / Control-Variate IPW estimator
        if audited:
            loss_hat = m_hat + (aud_loss - m_hat) / p_t
        else:
            loss_hat = m_hat

        # Track Theorem 1 conditional variance W_t = ((1 - p_t)/p_t) * (ell_aud - m_hat)^2
        if audited:
            aud_counterfactual = aud_loss
        elif self.cfg.loss_type == "frac":
            obs_cf = needed_mask & aud_mask
            aud_counterfactual = (
                0.0
                if not np.any(obs_cf)
                else float(np.mean(tau_t > np.clip(prop_scores[obs_cf], 0.0, 1.0)))
            )
        else:
            aud_counterfactual = loss_from_critical(
                tau_t, critical_threshold(prop_scores, needed_mask & aud_mask)
            )
        if p_t > 0.0:
            self.history_w_var.append(((1.0 - p_t) / p_t) * ((aud_counterfactual - m_hat) ** 2))
        else:
            self.history_w_var.append(0.0)

        # Update integral state u (bounded unconditionally by Theorem 1)
        self.u = min(1.0, self.u + self.cfg.eta * (self.cfg.alpha - loss_hat))
        self.history_u.append(self.u)

        # On audit, store full curve and update online control-variate, sigma_t, & Mondrian shifts
        if audited:
            srvs = np.unique(graph.tool_servers[observed_n]) if np.any(observed_n) else None
            # Variance-stabilized curve weight: p_base / p_t corrects Z_t selection bias
            # without upweighting steady-state low-p audits over drift-burst audits.
            curve_w = p_base / p_t
            self.audit_records.append((self.t, tau_star_aud, curve_w, srvs))
            self._rec_t.append(self.t)
            self._rec_tau.append(float(tau_star_aud))
            self._rec_w.append(float(curve_w))
            if self.cfg.loss_type == "frac":
                if np.any(observed_n):
                    vals = np.clip(prop_scores[observed_n], 0.0, 1.0)
                    w_atom = float(curve_w / len(vals))
                    for v_sc in vals:
                        self._atom_t.append(self.t)
                        self._atom_tau.append(float(v_sc))
                        self._atom_w.append(w_atom)
                else:
                    self._atom_t.append(self.t)
                    self._atom_tau.append(1.0)
                    self._atom_w.append(float(curve_w))

            if self.cfg.drift_schedule == "optimal_sigma":
                resid = abs(float(aud_loss) - float(m_hat))
                self._global_sigma = 0.65 * self._global_sigma + 0.35 * resid
                for sid in touched_servers:
                    prev_sig = self._server_sigma.get(sid, resid)
                    self._server_sigma[sid] = 0.65 * prev_sig + 0.35 * resid

            if self.cfg.use_control_variate and 0.0 < tau_t <= 1.0:
                if self.cfg.mode == "mode_a":
                    self._pred_a.update(x_pre, aud_loss, weight=curve_w)
                else:
                    self._pred_b.update(x_post, aud_loss, weight=curve_w)

            if self.cfg.use_mondrian_servers and np.any(observed_n):
                for m in np.unique(graph.tool_servers[observed_n]):
                    m_int = int(m)
                    m_mask = observed_n & (graph.tool_servers == m_int)
                    m_tau_star = critical_threshold(prop_scores, m_mask)
                    m_loss = 1.0 if tau_t > m_tau_star else 0.0
                    cnt = self._server_counts.get(m_int, 0.0) + (1.0 / p_t)
                    self._server_counts[m_int] = cnt
                    shrink = cnt / (cnt + self.cfg.mondrian_prior)
                    prev_d = self._server_delta.get(m_int, 0.0)
                    new_d = prev_d + self.cfg.mondrian_eta * shrink * (m_loss - self.cfg.alpha) / p_t
                    self._server_delta[m_int] = float(
                        np.clip(new_d, -self.cfg.mondrian_max_shift, self.cfg.mondrian_max_shift)
                    )
                # Zero-center deltas so global threshold scale stays unshifted
                if self._server_delta:
                    mean_d = float(np.mean(list(self._server_delta.values())))
                    for k_sid in self._server_delta:
                        self._server_delta[k_sid] = float(
                            np.clip(
                                self._server_delta[k_sid] - mean_d,
                                -self.cfg.mondrian_max_shift,
                                self.cfg.mondrian_max_shift,
                            )
                        )

        return StepResult(
            round_idx=self.t,
            tau=tau_t,
            tau_curve=tau_curve,
            u_state=self.u,
            p_audit=p_t,
            audited=audited,
            escalated=escalated,
            m_hat=m_hat,
            loss_hat=loss_hat,
            true_loss=true_loss,
            aud_loss=aud_loss,
            ref_miss=ref_miss,
            selected_mask=selected_mask,
            aud_mask=aud_mask,
            selected_tokens=selected_tokens,
            amortized_tokens=amortized_tokens,
            task_success=task_success,
        )
