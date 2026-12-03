"""Compare BAAI/bge-large-en-v1.5 and BAAI/bge-m3 vs bge-small-en-v1.5 on raw/clause recall & ranks."""

from __future__ import annotations

import os
os.environ["HF_HUB_DISABLE_XET"] = "1"

import time
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from calibrate_toolbox.benchmarks import (
    load_bfcl_multiturn,
    load_livemcpbench,
    load_mcpbench,
    load_taskbench,
    load_toolhop,
)
from scripts.test_clause_cqr_week2 import CACHE_DIR, make_sub_dataset, required_ranks, split_clauses


def encode_model_scores(model, queries, tool_texts, model_name: str, use_bge_prefix: bool):
    t_emb = model.encode(tool_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    q_texts = [q.query_text for q in queries]
    if use_bge_prefix:
        q_in = [f"Represent this sentence for searching relevant tools: {q}" for q in q_texts]
    else:
        q_in = q_texts
    q_emb = model.encode(q_in, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    raw = np.clip((np.asarray(q_emb @ t_emb.T, dtype=np.float64) + 1.0) * 0.5, 0.0, 1.0)

    # Clause-Max encoding
    all_cl, slices = [], []
    for q in queries:
        cls = split_clauses(q.query_text, max_clauses=10)
        st = len(all_cl)
        all_cl.extend(cls)
        slices.append((st, len(all_cl)))
    c_in = [f"Represent this sentence for searching relevant tools: {c}" for c in all_cl] if use_bge_prefix else all_cl
    c_emb = model.encode(c_in, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    c_mat = np.clip((np.asarray(c_emb @ t_emb.T, dtype=np.float64) + 1.0) * 0.5, 0.0, 1.0)
    cl_max = np.empty_like(raw)
    for i, (st, en) in enumerate(slices):
        cl_max[i] = np.max(c_mat[st:en], axis=0)
    return raw, cl_max


def stats_line(mat, needed_masks):
    kr = required_ranks(mat, needed_masks)
    r50 = float(np.mean(kr <= 50))
    r100 = float(np.mean(kr <= 100))
    r150 = float(np.mean(kr <= 150))
    return (
        f"p90={np.percentile(kr,90):5.1f} med={np.median(kr):5.1f} mean={np.mean(kr):5.1f} | "
        f"R@50={r50:.3f} R@100={r100:.3f} R@150={r150:.3f}"
    )


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    specs = [
        ("taskbench_pooled", "TaskBench-Pooled", lambda: load_taskbench("pooled")),
        ("toolhop", "ToolHop", load_toolhop),
        ("bfcl_multiturn", "BFCL-MultiTurn", load_bfcl_multiturn),
        ("livemcpbench", "LiveMCPBench", load_livemcpbench),
        ("mcpbench", "MCP-Bench", load_mcpbench),
    ]
    loaded = []
    for slug, name, loader in specs:
        ds = loader()
        z = np.load(CACHE_DIR / f"{slug}.npz")
        sel_idx = z["sel_idx"]
        queries = [ds.queries[int(i)] for i in sel_idx]
        ds_sub = make_sub_dataset(ds, queries)
        needed = np.array([ds_sub.needed_mask(q) for q in queries], dtype=bool)
        loaded.append((slug, name, ds_sub, queries, needed, np.asarray(z["dense"], dtype=np.float64)))

    print("Loading BAAI/bge-large-en-v1.5...", flush=True)
    t1 = time.time()
    m_large = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)
    print(f"Loaded bge-large in {time.time() - t1:.1f}s", flush=True)

    for slug, name, ds_sub, queries, needed, small_raw in loaded:
        t_s = time.time()
        raw_l, cl_l = encode_model_scores(m_large, queries, ds_sub.tool_texts, "bge-large", True)
        np.savez_compressed(
            CACHE_DIR / f"{slug}_bge_large.npz",
            raw_dense=raw_l.astype(np.float32),
            clause_dense=cl_l.astype(np.float32),
        )
        print(f"\n[{name}] V={ds_sub.num_tools}, Q={len(queries)} ({time.time()-t_s:.1f}s)")
        print(f"  bge-small raw : {stats_line(small_raw, needed)}")
        print(f"  bge-large raw : {stats_line(raw_l, needed)}")
        print(f"  bge-large cl  : {stats_line(cl_l, needed)}")

    del m_large
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    print("\nLoading BAAI/bge-m3 (multilingual En+Zh)...", flush=True)
    t2 = time.time()
    m_m3 = SentenceTransformer("BAAI/bge-m3", device=device)
    print(f"Loaded bge-m3 in {time.time() - t2:.1f}s", flush=True)

    for slug, name, ds_sub, queries, needed, _ in loaded:
        t_s = time.time()
        # bge-m3 does NOT use bge-en query instruction prefix
        raw_m, cl_m = encode_model_scores(m_m3, queries, ds_sub.tool_texts, "bge-m3", False)
        np.savez_compressed(
            CACHE_DIR / f"{slug}_bge_m3.npz",
            raw_dense=raw_m.astype(np.float32),
            clause_dense=cl_m.astype(np.float32),
        )
        print(f"\n[{name}] bge-m3 ({time.time()-t_s:.1f}s):")
        print(f"  bge-m3 raw    : {stats_line(raw_m, needed)}")
        print(f"  bge-m3 cl     : {stats_line(cl_m, needed)}")


if __name__ == "__main__":
    main()
