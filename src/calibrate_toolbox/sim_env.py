"""Realistic multi-server MCP simulation environment with DAG chains, drift, and censored feedback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph import ToolGraph


@dataclass
class QuerySample:
    scores: np.ndarray
    needed_mask: np.ndarray
    graph: ToolGraph
    primary_server: int
    complexity: int  # number of tools in N(q)


class MCPEnvironment:
    """Simulates a 250-tool, 15-server MCP ecosystem with realistic scoring & drift."""

    def __init__(
        self,
        num_servers: int = 15,
        tools_per_server: int = 16,
        seed: int = 42,
        skewed_servers: bool = False,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.num_servers = num_servers
        self.tools_per_server = tools_per_server
        self.num_tools = num_servers * tools_per_server
        self.skewed_servers = skewed_servers

        self.tool_servers = np.repeat(np.arange(num_servers), tools_per_server)
        self.tool_tokens = self.rng.integers(90, 210, size=self.num_tools).astype(np.float64)

        # Build realistic DAGs inside servers + ~15% cross-server edges
        # Each server has 3 tiers: prerequisites (0..4), mid-tools (5..10), terminal tools (11..15)
        self.edges: List[Tuple[int, int]] = []
        self.server_chains: Dict[int, List[List[int]]] = {}
        for m in range(num_servers):
            base = m * tools_per_server
            chains_m: List[List[int]] = []
            # Build 6 multi-hop chains (length 2..4) and 4 single-tool endpoints per server
            for c_idx in range(6):
                prereq = base + (c_idx % 4)
                mid = base + 4 + (c_idx % 5)
                term = base + 10 + (c_idx % max(1, tools_per_server - 10))
                self.edges.append((prereq, mid))
                self.edges.append((mid, term))
                if c_idx % 2 == 0 and tools_per_server >= 15:
                    # 4-hop chain with an extra cross-server auth/lookup dependency
                    cross_srv = (m + 1) % num_servers
                    cross_prereq = cross_srv * tools_per_server + (c_idx % 3)
                    self.edges.append((cross_prereq, prereq))
                    chains_m.append([cross_prereq, prereq, mid, term])
                else:
                    chains_m.append([prereq, mid, term])
            # 2-hop chains
            for c_idx in range(3):
                p2 = base + ((c_idx + 1) % 4)
                t2 = base + 9 + (c_idx % max(1, tools_per_server - 9))
                self.edges.append((p2, t2))
                chains_m.append([p2, t2])
            self.server_chains[m] = chains_m

        # Deduplicate edges
        self.edges = sorted(set(self.edges))
        self.true_graph = ToolGraph(
            num_tools=self.num_tools,
            edges=self.edges,
            tool_servers=self.tool_servers,
            tool_tokens=self.tool_tokens,
        )

        # Server traffic probabilities and intrinsic hardness
        if skewed_servers:
            ranks = np.arange(1, num_servers + 1, dtype=np.float64)
            probs = 1.0 / (ranks ** 1.35)
            self.server_probs = probs / probs.sum()
            # Rare servers (m >= 10) have harder/lower semantic recall
            self.server_score_offset = np.array(
                [0.0 if m < 10 else -0.18 for m in range(num_servers)], dtype=np.float64
            )
        else:
            self.server_probs = np.ones(num_servers) / num_servers
            self.server_score_offset = np.zeros(num_servers, dtype=np.float64)

        # Drift states
        self.server_hashes: Dict[int, str] = {m: f"v1_{m}" for m in range(num_servers)}
        self.paraphrase_penalty: Dict[int, float] = {m: 0.0 for m in range(num_servers)}
        self.confusable_boost: Dict[int, float] = {m: 0.0 for m in range(num_servers)}
        self.active_graph: ToolGraph = self.true_graph

    def apply_corrupted_graph(
        self, drop_frac: float = 0.0, add_spurious_frac: float = 0.0, edge_weight: float = 1.0
    ) -> ToolGraph:
        """Return a corrupted working graph for Graph-Invariance & ablation tests."""
        kept = [e for e in self.edges if self.rng.random() >= drop_frac]
        n_spurious = int(round(len(self.edges) * add_spurious_frac))
        for _ in range(n_spurious):
            u = int(self.rng.integers(0, self.num_tools))
            v = int(self.rng.integers(0, self.num_tools))
            if u != v:
                kept.append((u, v))
        kept = sorted(set(kept))
        weights = [edge_weight] * len(kept) if edge_weight < 1.0 else None
        return ToolGraph(
            num_tools=self.num_tools,
            edges=kept,
            weights=weights,
            tool_servers=self.tool_servers,
            tool_tokens=self.tool_tokens,
        )

    def inject_drift_paraphrase(self, server_ids: List[int], penalty: float = 0.22) -> None:
        """Simulate description paraphrase or tool replacement lowering semantic scores."""
        for m in server_ids:
            self.paraphrase_penalty[m] += penalty
            self.server_hashes[m] = self.server_hashes[m] + "_para"

    def inject_drift_confusables(self, server_ids: List[int], boost: float = 0.28) -> None:
        """Simulate tool additions / near-duplicate distractor tools competing in top-k."""
        for m in server_ids:
            self.confusable_boost[m] += boost
            self.server_hashes[m] = self.server_hashes[m] + "_dup"

    def inject_workload_shift(self) -> None:
        """Shift query mix toward harder multi-server chains without schema changes."""
        weights = np.ones(self.num_servers, dtype=np.float64)
        weights[-5:] = 4.5
        self.server_probs = weights / weights.sum()
        for m in range(self.num_servers - 5, self.num_servers):
            self.server_score_offset[m] -= 0.08

    def sample_query(self, working_graph: Optional[ToolGraph] = None) -> QuerySample:
        """Sample a realistic query with semantic scores & dependency-closed needed tools."""
        g = working_graph if working_graph is not None else self.active_graph
        m = int(self.rng.choice(self.num_servers, p=self.server_probs))
        base = m * self.tools_per_server

        # Mixture of 1-tool queries (35%), 2..4-hop single chains (50%), 2-chain tasks (15%)
        u_type = float(self.rng.random())
        needed = np.zeros(self.num_tools, dtype=bool)
        terminals: List[int] = []
        if u_type < 0.35:
            # Simple 1-tool query on an endpoint
            t_tool = base + int(self.rng.integers(6, 10))
            needed[t_tool] = True
            terminals.append(t_tool)
        elif u_type < 0.85:
            chain = self.server_chains[m][int(self.rng.integers(0, len(self.server_chains[m])))]
            needed[chain] = True
            terminals.append(chain[-1])
        else:
            c1, c2 = self.rng.choice(len(self.server_chains[m]), size=2, replace=False)
            for idx in (c1, c2):
                ch = self.server_chains[m][int(idx)]
                needed[ch] = True
                terminals.append(ch[-1])

        # Base semantic noise across irrelevant tools (Beta distribution + hard distractors)
        scores = self.rng.beta(1.2, 6.5, size=self.num_tools)
        # Same-server irrelevant tools are semantically closer distractors
        srv_mask = self.tool_servers == m
        scores[srv_mask] = np.maximum(scores[srv_mask], self.rng.beta(2.0, 4.5, size=int(np.sum(srv_mask))))

        # Confusable near-duplicate distractors due to drift
        for sid, c_boost in self.confusable_boost.items():
            if c_boost > 0.0:
                s_idx = np.where(self.tool_servers == sid)[0][:4]
                scores[s_idx] = np.clip(scores[s_idx] + c_boost, 0.0, 0.98)

        # Score needed tools realistically:
        # Terminal tools match query text well; prerequisites score MUCH lower!
        offset = self.server_score_offset[m] - self.paraphrase_penalty[m]
        for u in np.where(needed)[0]:
            if u in terminals:
                scores[u] = float(np.clip(self.rng.normal(0.76 + offset, 0.11), 0.15, 0.99))
            else:
                # Prerequisite tool gets weak semantic match to user prompt
                scores[u] = float(np.clip(self.rng.normal(0.30 + offset, 0.12), 0.02, 0.85))

        return QuerySample(
            scores=np.clip(scores, 0.0, 1.0),
            needed_mask=needed,
            graph=g,
            primary_server=m,
            complexity=int(np.sum(needed)),
        )

    def simulate_agent_execution(
        self,
        exposed_mask: np.ndarray,
        needed_mask: np.ndarray,
        escape_hatch_prob: float = 0.35,
        distraction_threshold: int = 80,
    ) -> Dict[str, object]:
        """Simulate LLM agent execution with realistic confounding and distraction.

        - If any needed tool is missing: agent fails; emits ToolNotFound/fail_signal
          with probability 0.70 (else hallucinates silently), and calls escape hatch
          with probability `escape_hatch_prob`.
        - If all needed tools are present: LLM still has ~10% baseline execution error
          (confounding!), plus mild context-bloat distraction when |exposed| > 80.
        """
        missing = not bool(np.all(exposed_mask[needed_mask]))
        n_exposed = int(np.sum(exposed_mask))

        if missing:
            fail_sig = 1.0 if self.rng.random() < 0.70 else 0.0
            esc_sig = 1.0 if self.rng.random() < escape_hatch_prob else 0.0
            low_conf = 1.0 if (fail_sig > 0.5 or self.rng.random() < 0.45) else 0.0
            return {
                "success": False,
                "fail_signal": fail_sig,
                "escape_signal": esc_sig,
                "low_conf": low_conf,
                "used_mask": needed_mask & exposed_mask,
            }

        # All needed tools present; intrinsic LLM error + context-size distraction
        distraction = 0.0
        if n_exposed > distraction_threshold:
            distraction = min(0.08, 0.0005 * (n_exposed - distraction_threshold))
        p_llm_err = 0.10 + distraction
        llm_failed = bool(self.rng.random() < p_llm_err)
        esc_sig = 1.0 if (llm_failed and self.rng.random() < 0.05) else 0.0  # occasional false alarm
        return {
            "success": not llm_failed,
            "fail_signal": 1.0 if llm_failed else 0.0,
            "escape_signal": esc_sig,
            "low_conf": 1.0 if (llm_failed or self.rng.random() < 0.10) else 0.0,
            "used_mask": needed_mask & exposed_mask,
        }
