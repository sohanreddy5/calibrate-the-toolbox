"""Export standalone reproducible MCP-Drift benchmark suites grounded in real MCP registries."""

from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from calibrate_toolbox.benchmarks import load_bfcl_multiturn, load_mcpbench, load_taskbench
from calibrate_toolbox.graph_builder import build_bidirectional_workflow_graph
from calibrate_toolbox.mcp_drift import (
    build_real_mcp_drift_benchmark,
    encode_mutated_hybrid_scores,
    save_mcp_drift_suite,
)
from scripts.run_week2_real_benchmarks import CACHE_DIR, make_sub_dataset

ROOT = Path(__file__).resolve().parent.parent
DRIFT_DIR = ROOT / "data" / "mcp_drift"


def main() -> None:
    t0 = time.time()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dense_st = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)

    rng = np.random.default_rng(2027)
    exported = {}

    # 1. TaskBench-Pooled: all 5 regimes (add_remove, paraphrase, confusables, workload_shift, combined)
    ds_tb = load_taskbench("pooled")
    sel_tb = np.load(CACHE_DIR / "taskbench_pooled.npz")["sel_idx"]
    qs_tb = [ds_tb.queries[int(i)] for i in sel_tb]
    ds_tb_sub = make_sub_dataset(ds_tb, qs_tb)
    clean_tb = encode_mutated_hybrid_scores(ds_tb_sub.tool_texts, qs_tb, ds_tb_sub.tool_servers, dense_st)
    perm_tb = rng.permutation(len(qs_tb))
    tr_tb, cal_tb, ev_tb = perm_tb[:500], perm_tb[500:900], perm_tb[900:]
    g_tb = build_bidirectional_workflow_graph(ds_tb_sub, tr_tb, min_cond_prob=0.30, max_partners_per_seed=2, weighted=False)

    for regime in ["add_remove", "paraphrase", "confusables", "workload_shift", "combined"]:
        suite = build_real_mcp_drift_benchmark(
            ds_tb_sub,
            clean_scores=clean_tb,
            base_graph=g_tb,
            cal_idx=cal_tb,
            eval_idx=ev_tb,
            dense_model=dense_st,
            regime=regime,
            suite_name=f"taskbench_{regime}",
            steps=1600 if regime == "combined" else 1200,
            seed=2027,
        )
        out_dir = DRIFT_DIR / f"taskbench_{regime}"
        save_mcp_drift_suite(suite, out_dir)
        exported[f"taskbench_{regime}"] = {
            "num_tools": suite.num_tools,
            "num_steps": int(suite.scores.shape[0]),
            "shock_steps": suite.shock_steps,
        }
        print(f"Exported taskbench_{regime:15s}: V={suite.num_tools}, T={suite.scores.shape[0]}, shocks={suite.shock_steps}", flush=True)

    # 2. BFCL-MultiTurn & MCP-Bench combined production streams
    for slug, loader, tr_frac, cal_frac in [
        ("bfcl_multiturn", load_bfcl_multiturn, 0.34, 0.30),
        ("mcpbench", load_mcpbench, 0.34, 0.30),
    ]:
        ds = loader()
        sel = np.load(CACHE_DIR / f"{slug}.npz")["sel_idx"]
        qs = [ds.queries[int(i)] for i in sel]
        ds_sub = make_sub_dataset(ds, qs)
        clean_sc = encode_mutated_hybrid_scores(ds_sub.tool_texts, qs, ds_sub.tool_servers, dense_st)
        perm = rng.permutation(len(qs))
        n_tr, n_cal = max(20, int(tr_frac * len(qs))), max(20, int(cal_frac * len(qs)))
        tr, cal, ev = perm[:n_tr], perm[n_tr : n_tr + n_cal], perm[n_tr + n_cal :]
        g_bi = build_bidirectional_workflow_graph(ds_sub, tr, min_cond_prob=0.25, max_partners_per_seed=3, weighted=True)
        suite = build_real_mcp_drift_benchmark(
            ds_sub,
            clean_scores=clean_sc,
            base_graph=g_bi,
            cal_idx=cal,
            eval_idx=ev,
            dense_model=dense_st,
            regime="combined",
            suite_name=f"{slug}_combined",
            steps=1200,
            seed=2027,
        )
        save_mcp_drift_suite(suite, DRIFT_DIR / f"{slug}_combined")
        exported[f"{slug}_combined"] = {
            "num_tools": suite.num_tools,
            "num_steps": int(suite.scores.shape[0]),
            "shock_steps": suite.shock_steps,
        }
        print(f"Exported {slug}_combined: V={suite.num_tools}, T={suite.scores.shape[0]}, shocks={suite.shock_steps}", flush=True)

    (DRIFT_DIR / "index.json").write_text(json.dumps(exported, indent=2))
    print(f"Exported {len(exported)} standalone MCP-Drift suites to {DRIFT_DIR} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
