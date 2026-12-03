"""MCP-Drift: Standalone reproducible benchmark suite for non-stationary MCP tool routing."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .benchmarks import BenchmarkDataset, BenchmarkQuery
from .graph import ToolGraph
from .routers import BM25Router


_PARA_SYNONYMS: Tuple[Tuple[str, str], ...] = (
    (r"\bbook\b", "reserve"),
    (r"\bsearch\b", "query"),
    (r"\bfind\b", "locate"),
    (r"\bcreate\b", "initialize"),
    (r"\bgenerate\b", "synthesize"),
    (r"\bconvert\b", "transform"),
    (r"\bget\b", "retrieve"),
    (r"\bfetch\b", "pull"),
    (r"\bimage\b", "visual"),
    (r"\baudio\b", "sound"),
    (r"\bvideo\b", "clip"),
    (r"\bdocument\b", "record"),
    (r"\bfile\b", "artifact"),
    (r"\bdirectory\b", "folder"),
    (r"\bparameters\s*:", "args:"),
    (r"\bspecific\b", "designated"),
    (r"\buser\b", "client"),
    (r"\btext\b", "prose"),
)


def paraphrase_tool_schema(tool_text: str) -> str:
    """Apply realistic docstring + endpoint aliasing & terse parameter compression."""
    lines = tool_text.strip().splitlines()
    if not lines:
        return tool_text
    header = lines[0]
    body = " ".join(lines[1:]) if len(lines) > 1 else lines[0]
    mutated_hdr = header
    mutated = body
    for pat, repl in _PARA_SYNONYMS:
        mutated_hdr = re.sub(pat, repl, mutated_hdr, flags=re.IGNORECASE)
        mutated = re.sub(pat, repl, mutated, flags=re.IGNORECASE)
    # Replace underscores in header token segments after :: so exact identifier overlap drops
    if "::" in mutated_hdr:
        srv, ep = mutated_hdr.split("::", 1)
        for pat, repl in _PARA_SYNONYMS:
            ep = re.sub(pat.replace(r"\b", ""), repl, ep, flags=re.IGNORECASE)
        mutated_hdr = f"{srv.strip()} :: op_{ep.strip().replace('_', ' ').strip()}"
    if "args:" in mutated.lower():
        idx = mutated.lower().find("args:")
        mutated = mutated[: idx + 5] + " typed structured payload."
    elif len(mutated) > 95:
        mutated = mutated[:95].rsplit(" ", 1)[0] + "."
    return f"{mutated_hdr}\n{mutated}".strip()


def make_confusable_tool_text(tool_text: str, variant_tag: str = "legacy_v1") -> str:
    """Construct a high-similarity confusable staging/legacy duplicate tool schema."""
    lines = tool_text.strip().splitlines()
    if not lines:
        return f"deprecated_{variant_tag}"
    header = lines[0]
    if "::" in header:
        srv, name = header.split("::", 1)
        new_hdr = f"{srv.strip()} :: {name.strip()}_{variant_tag}"
    else:
        new_hdr = f"{header}_{variant_tag}"
    rest = "\n".join(lines[1:]) if len(lines) > 1 else ""
    return f"{new_hdr}\n[Compatibility / {variant_tag} shadow endpoint] {rest}".strip()


def compute_server_schema_hashes(
    tool_texts: Sequence[str], tool_servers: np.ndarray, active_mask: Optional[np.ndarray] = None
) -> Dict[int, str]:
    """Deterministic per-server SHA-256 over active tool schemas (mirrors MCP tools/list)."""
    hashes: Dict[int, str] = {}
    for sid in sorted(set(int(m) for m in tool_servers)):
        h = hashlib.sha256()
        for tid in range(len(tool_texts)):
            if int(tool_servers[tid]) == sid and (active_mask is None or bool(active_mask[tid])):
                h.update(tool_texts[tid].encode("utf-8"))
                h.update(b"\n---\n")
        hashes[sid] = h.hexdigest()[:16]
    return hashes


@dataclass
class MCPDriftSuite:
    """Versioned real-registry non-stationary MCP drift episode/benchmark."""

    name: str
    regime: str  # "add_remove" | "paraphrase" | "confusables" | "workload_shift" | "combined"
    num_tools: int
    tool_names: List[str]
    tool_servers: np.ndarray
    tool_tokens: np.ndarray
    scores: np.ndarray  # (T, num_tools) real recomputed query-tool scores
    needed_masks: np.ndarray  # (T, num_tools) bool
    active_masks: np.ndarray  # (T, num_tools) bool (False = deprecated/inactive tool)
    server_hashes: List[Dict[int, str]]  # length T
    primary_servers: np.ndarray  # length T
    shock_steps: List[int]
    cal_scores: np.ndarray  # pre-drift clean scores (N_cal, num_tools)
    cal_needed: np.ndarray  # pre-drift clean needed_masks (N_cal, num_tools)
    base_graph: ToolGraph
    metadata: Dict[str, object]


def evaluate_drift_trace(
    losses: Sequence[float],
    audited: Sequence[bool],
    tokens: Sequence[float],
    shock_steps: Sequence[int],
    alpha: float = 0.10,
    p_min: float = 0.06,
    window: int = 120,
) -> Dict[str, object]:
    """Compute standardized MCP-Drift recovery, overshoot, and cost metrics."""
    l_arr = np.asarray(losses, dtype=np.float64)
    a_arr = np.asarray(audited, dtype=np.float64)
    t_arr = np.asarray(tokens, dtype=np.float64)
    n = len(l_arr)
    kernel = np.ones(min(window, n), dtype=np.float64) / min(window, n)
    rolled = np.convolve(l_arr, kernel, mode="valid")

    pre_end = min(shock_steps) if shock_steps else n
    pre_miss = float(np.mean(l_arr[:pre_end])) if pre_end > 0 else float(np.mean(l_arr))

    post_means: List[float] = []
    peak_overshoots: List[float] = []
    rec_latencies: List[int] = []
    for sk in shock_steps:
        hi = min(n, sk + window)
        post_means.append(float(np.mean(l_arr[sk:hi])) if hi > sk else 0.0)
        # Rolling window peaks overlapping [sk, sk + 2*window]
        r_lo = max(0, sk - window + 1)
        r_hi = min(len(rolled), sk + 2 * window)
        if r_hi > r_lo:
            seg = rolled[r_lo:r_hi]
            peak_overshoots.append(float(max(0.0, float(np.max(seg)) - alpha)))
        else:
            peak_overshoots.append(0.0)
        # Trailing window recovery latency: first step offset dt >= 20 after shock where trailing 80-step avg <= alpha + 0.03
        lat = min(300, n - sk)
        for off in range(30, min(350, n - sk + 1)):
            w_lo = max(sk, sk + off - 80)
            if float(np.mean(l_arr[w_lo : sk + off])) <= alpha + 0.03:
                lat = off
                break
        rec_latencies.append(int(lat))

    return {
        "overall_miss": float(np.mean(l_arr)),
        "pre_shock_miss": pre_miss,
        "post_shock_means": post_means,
        "peak_overshoots": peak_overshoots,
        "max_peak_overshoot": float(max(peak_overshoots)) if peak_overshoots else 0.0,
        "recovery_latencies": rec_latencies,
        "mean_recovery_latency": float(np.mean(rec_latencies)) if rec_latencies else 0.0,
        "audit_rate": float(np.mean(a_arr)),
        "excess_audit_rate": float(max(0.0, float(np.mean(a_arr)) - p_min)),
        "net_tokens": float(np.mean(t_arr)),
        "rolled": rolled.tolist(),
    }


def save_mcp_drift_suite(suite: MCPDriftSuite, directory: Path) -> None:
    """Persist standalone MCP-Drift benchmark artifacts (JSONL metadata + compressed arrays)."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": suite.name,
        "regime": suite.regime,
        "num_tools": suite.num_tools,
        "tool_names": suite.tool_names,
        "shock_steps": suite.shock_steps,
        "num_steps": int(suite.scores.shape[0]),
        "num_cal": int(suite.cal_scores.shape[0]),
        "base_graph_edges": suite.base_graph.edges,
        "base_graph_weights": suite.base_graph.weights,
        "metadata": suite.metadata,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with (directory / "server_hashes.jsonl").open("w") as f:
        for t, hmap in enumerate(suite.server_hashes):
            f.write(
                json.dumps(
                    {
                        "t": t,
                        "primary_server": int(suite.primary_servers[t]),
                        "hashes": {str(k): v for k, v in hmap.items()},
                    }
                )
                + "\n"
            )
    np.savez_compressed(
        directory / "suite_arrays.npz",
        tool_servers=suite.tool_servers.astype(np.int64),
        tool_tokens=suite.tool_tokens.astype(np.float32),
        scores=suite.scores.astype(np.float32),
        needed_masks=suite.needed_masks.astype(bool),
        active_masks=suite.active_masks.astype(bool),
        primary_servers=suite.primary_servers.astype(np.int64),
        cal_scores=suite.cal_scores.astype(np.float32),
        cal_needed=suite.cal_needed.astype(bool),
    )


def load_mcp_drift_suite(directory: Path) -> MCPDriftSuite:
    """Load a persisted MCP-Drift benchmark suite cleanly."""
    manifest = json.loads((directory / "manifest.json").read_text())
    arr = np.load(directory / "suite_arrays.npz")
    hashes: List[Dict[int, str]] = []
    with (directory / "server_hashes.jsonl").open() as f:
        for line in f:
            obj = json.loads(line)
            hashes.append({int(k): str(v) for k, v in obj["hashes"].items()})
    base_g = ToolGraph(
        num_tools=int(manifest["num_tools"]),
        edges=[tuple(e) for e in manifest["base_graph_edges"]],
        weights=manifest["base_graph_weights"],
        tool_servers=arr["tool_servers"],
        tool_tokens=arr["tool_tokens"],
    )
    return MCPDriftSuite(
        name=manifest["name"],
        regime=manifest["regime"],
        num_tools=int(manifest["num_tools"]),
        tool_names=manifest["tool_names"],
        tool_servers=arr["tool_servers"],
        tool_tokens=arr["tool_tokens"].astype(np.float64),
        scores=arr["scores"].astype(np.float64),
        needed_masks=arr["needed_masks"].astype(bool),
        active_masks=arr["active_masks"].astype(bool),
        server_hashes=hashes,
        primary_servers=arr["primary_servers"],
        shock_steps=manifest["shock_steps"],
        cal_scores=arr["cal_scores"].astype(np.float64),
        cal_needed=arr["cal_needed"].astype(bool),
        base_graph=base_g,
        metadata=manifest["metadata"],
    )


def encode_mutated_hybrid_scores(
    tool_texts: Sequence[str],
    queries: Sequence[BenchmarkQuery],
    tool_servers: np.ndarray,
    dense_model,
    use_bge_prefix: bool = True,
) -> np.ndarray:
    """Compute genuine recomputed dense + BM25 + server-affinity [0,1] scores on mutated schemas."""
    t_emb = dense_model.encode(
        list(tool_texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    q_texts = [q.query_text for q in queries]
    q_in = (
        [f"Represent this sentence for searching relevant tools: {qt}" for qt in q_texts]
        if use_bge_prefix
        else q_texts
    )
    q_emb = dense_model.encode(q_in, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    cos = np.asarray(q_emb @ t_emb.T, dtype=np.float64)
    d_cal = np.clip((cos - 0.35) / 0.50, 0.0, 1.0)
    b_mat = BM25Router(list(tool_texts)).score_batch(q_texts)

    z_d = (cos - np.mean(cos, axis=1, keepdims=True)) / np.maximum(1e-6, np.std(cos, axis=1, keepdims=True))
    z_sig = 1.0 / (1.0 + np.exp(-np.clip(z_d, -8.0, 8.0)))

    srv_aff = np.zeros_like(d_cal)
    for sid in np.unique(tool_servers):
        idx = np.flatnonzero(tool_servers == sid)
        vals = d_cal[:, idx]
        srv_aff[:, idx] = (
            np.mean(np.partition(vals, -2, axis=1)[:, -2:], axis=1, keepdims=True)
            if vals.shape[1] >= 2
            else vals
        )
    return np.clip(0.55 * d_cal + 0.25 * b_mat + 0.12 * z_sig + 0.08 * srv_aff, 0.0, 1.0)


def build_real_mcp_drift_benchmark(
    ds: BenchmarkDataset,
    clean_scores: np.ndarray,
    base_graph: ToolGraph,
    cal_idx: np.ndarray,
    eval_idx: np.ndarray,
    dense_model,
    regime: str = "combined",
    suite_name: str = "taskbench_mcp_drift",
    use_bge_prefix: bool = True,
    steps: int = 1600,
    seed: int = 2027,
) -> MCPDriftSuite:
    """Build deterministic real-registry MCP-Drift stream with actual schema text mutations.

    Regimes:
      - "paraphrase": rewrites tool docstrings & re-encodes real Dense+BM25 scores on servers != 0.
      - "confusables": appends n_conf near-duplicate endpoints & re-encodes expanded universe.
      - "add_remove": switches active endpoints to replacement/newly-registered aliases mid-stream.
      - "workload_shift": shifts query distribution to multi-hop rare servers with NO hash change.
      - "combined": staged stream (steady -> paraphrase -> confusables -> workload_shift).
    """
    rng = np.random.default_rng(seed)
    n_v = ds.num_tools
    eval_queries = [ds.queries[int(i)] for i in eval_idx]
    eval_needed = np.array([ds.needed_mask(q) for q in eval_queries], dtype=bool)
    eval_clean = clean_scores[eval_idx]

    srvs_unique = sorted(set(int(m) for m in ds.tool_servers))
    target_srvs = srvs_unique[1:] if len(srvs_unique) > 1 else srvs_unique
    srv0 = srvs_unique[0]

    # Map eval queries cleanly by primary server & hop count
    by_srv: Dict[int, List[int]] = {m: [] for m in srvs_unique}
    complex_pool: List[int] = []
    for pos, q in enumerate(eval_queries):
        by_srv.setdefault(int(q.primary_server), []).append(pos)
        if int(np.sum(eval_needed[pos])) >= 3:
            complex_pool.append(pos)
    if not complex_pool:
        complex_pool = list(range(len(eval_queries)))

    # Regime-specific schema mutations & real re-encoding
    if regime in ("confusables", "add_remove"):
        # Expand universe with real near-duplicate / paraphrased-replacement endpoints
        add_indices = [
            tid for tid in range(n_v) if int(ds.tool_servers[tid]) in (target_srvs if regime == "add_remove" else srvs_unique)
        ][: min(40, max(12, n_v // 3))]
        ext_texts = list(ds.tool_texts)
        ext_names = list(ds.tool_names)
        ext_servers = list(ds.tool_servers.tolist())
        ext_tokens = list(ds.tool_tokens.tolist())
        old_to_new: Dict[int, int] = {}
        for tid in add_indices:
            new_tid = len(ext_texts)
            if regime == "add_remove":
                tag = "v2"
                ext_texts.append(paraphrase_tool_schema(ds.tool_texts[tid]))
            else:
                tag = "legacy_shadow"
                ext_texts.append(make_confusable_tool_text(ds.tool_texts[tid], variant_tag=tag))
            ext_names.append(f"{ds.tool_names[tid]}_{tag}")
            ext_servers.append(int(ds.tool_servers[tid]))
            ext_tokens.append(float(ds.tool_tokens[tid]))
            old_to_new[tid] = new_tid

        n_ext = len(ext_texts)
        ext_servers_arr = np.asarray(ext_servers, dtype=np.int64)
        ext_tokens_arr = np.asarray(ext_tokens, dtype=np.float64)
        all_eval_ext = encode_mutated_hybrid_scores(
            ext_texts, eval_queries, ext_servers_arr, dense_model, use_bge_prefix=use_bge_prefix
        )
        cal_ext_sc = np.zeros((len(cal_idx), n_ext), dtype=np.float64)
        cal_ext_sc[:, :n_v] = clean_scores[cal_idx]
        cal_ext_nd = np.zeros((len(cal_idx), n_ext), dtype=bool)
        for j, ci in enumerate(cal_idx):
            cal_ext_nd[j, :n_v] = ds.needed_mask(ds.queries[int(ci)])

        ext_graph = ToolGraph(
            num_tools=n_ext,
            edges=base_graph.edges,
            weights=base_graph.weights,
            tool_servers=ext_servers_arr,
            tool_tokens=ext_tokens_arr,
        )

        shock = steps // 3
        active_pre = np.zeros(n_ext, dtype=bool)
        active_pre[:n_v] = True
        active_post = active_pre.copy()
        if regime == "add_remove":
            # Deprecate old endpoints, activate v2_endpoints (with paraphrase penalty)
            for old_id, new_id in old_to_new.items():
                active_post[old_id] = False
                active_post[new_id] = True
            h_pre = compute_server_schema_hashes(ext_texts, ext_servers_arr, active_pre)
            h_post = compute_server_schema_hashes(ext_texts, ext_servers_arr, active_post)
        else:
            # Confusables: all old + new legacy shadows active concurrently
            active_post[:] = True
            h_pre = compute_server_schema_hashes(ext_texts, ext_servers_arr, active_pre)
            h_post = compute_server_schema_hashes(ext_texts, ext_servers_arr, active_post)

        sc_out = np.zeros((steps, n_ext), dtype=np.float64)
        nd_out = np.zeros((steps, n_ext), dtype=bool)
        act_out = np.zeros((steps, n_ext), dtype=bool)
        p_srv_out = np.zeros(steps, dtype=np.int64)
        hashes_out: List[Dict[int, str]] = []

        for t in range(steps):
            qi = int(rng.integers(0, len(eval_queries)))
            p_srv_out[t] = int(eval_queries[qi].primary_server)
            if t < shock:
                sc_out[t, :n_v] = eval_clean[qi]
                sc_out[t, ~active_pre] = 0.0
                nd_out[t, :n_v] = eval_needed[qi]
                act_out[t] = active_pre
                hashes_out.append(h_pre)
            else:
                row = all_eval_ext[qi].copy()
                row[~active_post] = 0.0
                sc_out[t] = row
                if regime == "add_remove":
                    for u in np.flatnonzero(eval_needed[qi]):
                        if int(u) in old_to_new:
                            nd_out[t, old_to_new[int(u)]] = True
                        else:
                            nd_out[t, int(u)] = True
                else:
                    nd_out[t, :n_v] = eval_needed[qi]
                act_out[t] = active_post
                hashes_out.append(h_post)

        return MCPDriftSuite(
            name=suite_name,
            regime=regime,
            num_tools=n_ext,
            tool_names=ext_names,
            tool_servers=ext_servers_arr,
            tool_tokens=ext_tokens_arr,
            scores=sc_out,
            needed_masks=nd_out,
            active_masks=act_out,
            server_hashes=hashes_out,
            primary_servers=p_srv_out,
            shock_steps=[shock],
            cal_scores=cal_ext_sc,
            cal_needed=cal_ext_nd,
            base_graph=ext_graph,
            metadata={"source": ds.name, "added_tools": len(add_indices)},
        )

    # Paraphrase / Workload_Shift / Combined on universe V (+ real shadow endpoints when combined)
    para_texts = [
        paraphrase_tool_schema(ds.tool_texts[tid]) if int(ds.tool_servers[tid]) in target_srvs else ds.tool_texts[tid]
        for tid in range(n_v)
    ]
    eval_para = encode_mutated_hybrid_scores(
        para_texts, eval_queries, ds.tool_servers, dense_model, use_bge_prefix=use_bge_prefix
    )
    h_clean = compute_server_schema_hashes(ds.tool_texts, ds.tool_servers)
    h_para = compute_server_schema_hashes(para_texts, ds.tool_servers)

    if regime == "combined":
        add_ids = [tid for tid in range(n_v) if int(ds.tool_servers[tid]) == srv0][: min(12, max(6, n_v // 8))]
        comb_texts = list(para_texts) + [
            make_confusable_tool_text(ds.tool_texts[tid], "legacy_shadow") for tid in add_ids
        ]
        comb_names = list(ds.tool_names) + [f"{ds.tool_names[tid]}_legacy_shadow" for tid in add_ids]
        comb_servers = np.asarray(
            list(ds.tool_servers.tolist()) + [srv0] * len(add_ids), dtype=np.int64
        )
        comb_tokens = np.asarray(
            list(ds.tool_tokens.tolist()) + [float(ds.tool_tokens[tid]) for tid in add_ids],
            dtype=np.float64,
        )
        n_comb = len(comb_texts)
        eval_both = encode_mutated_hybrid_scores(
            comb_texts, eval_queries, comb_servers, dense_model, use_bge_prefix=use_bge_prefix
        )
        act_pre_c = np.zeros(n_comb, dtype=bool); act_pre_c[:n_v] = True
        act_post_c = np.ones(n_comb, dtype=bool)
        h_c_clean = compute_server_schema_hashes(list(ds.tool_texts) + comb_texts[n_v:], comb_servers, act_pre_c)
        h_c_para = compute_server_schema_hashes(comb_texts, comb_servers, act_pre_c)
        h_c_both = compute_server_schema_hashes(comb_texts, comb_servers, act_post_c)

        shock_steps = [steps // 4, steps // 2, (3 * steps) // 4]
        cal_sc = np.zeros((len(cal_idx), n_comb), dtype=np.float64)
        cal_sc[:, :n_v] = clean_scores[cal_idx]
        cal_nd = np.zeros((len(cal_idx), n_comb), dtype=bool)
        for j, ci in enumerate(cal_idx):
            cal_nd[j, :n_v] = ds.needed_mask(ds.queries[int(ci)])
        comb_graph = ToolGraph(
            num_tools=n_comb,
            edges=base_graph.edges,
            weights=base_graph.weights,
            tool_servers=comb_servers,
            tool_tokens=comb_tokens,
        )
        sc_out = np.zeros((steps, n_comb), dtype=np.float64)
        nd_out = np.zeros((steps, n_comb), dtype=bool)
        act_out = np.zeros((steps, n_comb), dtype=bool)
        p_srv_out = np.zeros(steps, dtype=np.int64)
        hashes_out = []
        for t in range(steps):
            if t < shock_steps[0]:
                qi = int(rng.integers(0, len(eval_queries)))
                sc_out[t, :n_v] = eval_clean[qi]
                act_out[t] = act_pre_c
                hashes_out.append(h_c_clean)
            elif t < shock_steps[1]:
                qi = int(rng.integers(0, len(eval_queries)))
                sc_out[t, :n_v] = eval_para[qi]
                act_out[t] = act_pre_c
                hashes_out.append(h_c_para)
            elif t < shock_steps[2]:
                qi = int(rng.integers(0, len(eval_queries)))
                sc_out[t] = eval_both[qi]
                act_out[t] = act_post_c
                hashes_out.append(h_c_both)
            else:
                qi = int(rng.choice(complex_pool))
                sc_out[t] = eval_both[qi]
                act_out[t] = act_post_c
                hashes_out.append(h_c_both)
            nd_out[t, :n_v] = eval_needed[qi]
            p_srv_out[t] = int(eval_queries[qi].primary_server)

        return MCPDriftSuite(
            name=suite_name,
            regime=regime,
            num_tools=n_comb,
            tool_names=comb_names,
            tool_servers=comb_servers,
            tool_tokens=comb_tokens,
            scores=sc_out,
            needed_masks=nd_out,
            active_masks=act_out,
            server_hashes=hashes_out,
            primary_servers=p_srv_out,
            shock_steps=shock_steps,
            cal_scores=cal_sc,
            cal_needed=cal_nd,
            base_graph=comb_graph,
            metadata={"source": ds.name, "regime": regime, "added_confusables": len(add_ids)},
        )

    cal_sc = clean_scores[cal_idx]
    cal_nd = np.array([ds.needed_mask(ds.queries[int(ci)]) for ci in cal_idx], dtype=bool)
    sc_out = np.zeros((steps, n_v), dtype=np.float64)
    nd_out = np.zeros((steps, n_v), dtype=bool)
    act_out = np.ones((steps, n_v), dtype=bool)
    p_srv_out = np.zeros(steps, dtype=np.int64)
    hashes_out = []
    shock_steps = [steps // 3]

    for t in range(steps):
        if regime == "paraphrase":
            qi = int(rng.integers(0, len(eval_queries)))
            sc_out[t] = eval_clean[qi] if t < shock_steps[0] else eval_para[qi]
            nd_out[t] = eval_needed[qi]
            p_srv_out[t] = int(eval_queries[qi].primary_server)
            hashes_out.append(h_clean if t < shock_steps[0] else h_para)
        else:
            if t < shock_steps[0]:
                pool = by_srv.get(srv0, list(range(len(eval_queries)))) or list(range(len(eval_queries)))
                qi = int(rng.choice(pool))
            else:
                qi = int(rng.choice(complex_pool))
            sc_out[t] = eval_clean[qi]
            nd_out[t] = eval_needed[qi]
            p_srv_out[t] = int(eval_queries[qi].primary_server)
            hashes_out.append(h_clean)

    return MCPDriftSuite(
        name=suite_name,
        regime=regime,
        num_tools=n_v,
        tool_names=list(ds.tool_names),
        tool_servers=ds.tool_servers.copy(),
        tool_tokens=ds.tool_tokens.copy(),
        scores=sc_out,
        needed_masks=nd_out,
        active_masks=act_out,
        server_hashes=hashes_out,
        primary_servers=p_srv_out,
        shock_steps=shock_steps,
        cal_scores=cal_sc,
        cal_needed=cal_nd,
        base_graph=base_graph,
        metadata={"source": ds.name, "regime": regime},
    )
