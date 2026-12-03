"""Compute and cache BM25, Dense (BGE-small), Cross-Encoder scores, and zero-shot G_io."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from calibrate_toolbox.benchmarks import (
    load_bfcl_multiturn,
    load_livemcpbench,
    load_mcpbench,
    load_taskbench,
    load_toolhop,
)
from calibrate_toolbox.graph_builder import build_schema_io_graph
from calibrate_toolbox.routers import BM25Router, CrossEncoderRouter, DenseRouter

CACHE_DIR = Path(__file__).resolve().parent.parent / "results" / "scores_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    datasets = [
        ("taskbench_pooled", load_taskbench("pooled")),
        ("toolhop", load_toolhop()),
        ("bfcl_multiturn", load_bfcl_multiturn()),
        ("livemcpbench", load_livemcpbench()),
        ("mcpbench", load_mcpbench()),
    ]

    # Load Dense & CrossEncoder models once across all datasets
    print("Loading Dense (BAAI/bge-small-en-v1.5) and CrossEncoder...", flush=True)
    from sentence_transformers import CrossEncoder, SentenceTransformer
    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dense_st = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    cross_ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device, max_length=256)

    summary = {}
    for slug, ds in datasets:
        t_ds = time.time()
        rng = np.random.default_rng(42)
        if len(ds.queries) > 1500:
            sel_idx = np.sort(rng.choice(len(ds.queries), size=1500, replace=False))
            queries = [ds.queries[int(i)] for i in sel_idx]
        else:
            sel_idx = np.arange(len(ds.queries))
            queries = ds.queries

        q_texts = [q.query_text for q in queries]
        print(f"\n[{slug}] tools={ds.num_tools}, queries={len(queries)}", flush=True)

        # 1. BM25
        bm25 = BM25Router(ds.tool_texts)
        s_bm25 = bm25.score_batch(q_texts)

        # 2. Dense (reuse loaded model)
        tool_emb = dense_st.encode(
            ds.tool_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        prefixed_q = [f"Represent this sentence for searching relevant tools: {q}" for q in q_texts]
        q_emb = dense_st.encode(
            prefixed_q, batch_size=64, normalize_embeddings=True, show_progress_bar=False
        )
        s_dense = np.clip((np.asarray(q_emb @ tool_emb.T, dtype=np.float64) + 1.0) * 0.5, 0.0, 1.0)

        # 3. Cross-Encoder reranking top-min(50, |V|)
        pref_m = min(50, ds.num_tools)
        s_cross = np.zeros_like(s_dense)
        if ds.num_tools <= pref_m:
            cand_lists = [np.arange(ds.num_tools) for _ in q_texts]
        else:
            cand_lists = [np.argpartition(s_dense[i], -pref_m)[-pref_m:] for i in range(len(q_texts))]
            # Tail strictly <= 0.09 < 0.10 floor of reranked candidates
            s_cross[:] = 0.09 * s_dense
        short_tool_texts = [t[:450] for t in ds.tool_texts]
        pairs = []
        meta = []
        for i, q in enumerate(q_texts):
            q_short = q[:350]
            for tid in cand_lists[i]:
                pairs.append((q_short, short_tool_texts[int(tid)]))
                meta.append((i, int(tid)))
        logits = np.asarray(cross_ce.predict(pairs, batch_size=256, show_progress_bar=False), dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip((logits + 7.0) / 3.0, -20.0, 20.0)))
        for (i, tid), p in zip(meta, probs):
            s_cross[i, tid] = 0.10 + 0.90 * float(p)

        # 4. Zero-shot Schema I/O graph G_io
        g_io = build_schema_io_graph(ds, dense_model=dense_st, top_k_in=2, sim_threshold=0.60, weighted=True)
        io_edges = np.array(g_io.edges, dtype=np.int64) if g_io.edges else np.zeros((0, 2), dtype=np.int64)
        io_weights = np.array(
            [w for edges_list in g_io._adj_out for _, w in edges_list], dtype=np.float64
        )
        # Re-extract edge list paired with exact weights cleanly
        io_e_list = []
        io_w_list = []
        for u in range(g_io.num_tools):
            for v, w in g_io._adj_out[u]:
                io_e_list.append((u, v))
                io_w_list.append(w)

        np.savez_compressed(
            CACHE_DIR / f"{slug}.npz",
            sel_idx=sel_idx,
            bm25=s_bm25.astype(np.float32),
            dense=s_dense.astype(np.float32),
            cross=s_cross.astype(np.float32),
            io_edges=np.array(io_e_list, dtype=np.int64) if io_e_list else np.zeros((0, 2), dtype=np.int64),
            io_weights=np.array(io_w_list, dtype=np.float32) if io_w_list else np.zeros((0,), dtype=np.float32),
        )

        # Quick diagnostic: chain recall at top-10, top-20, top-50 (raw vs + G_io closure)
        stats = {"num_tools": ds.num_tools, "num_queries": len(queries), "io_edges": len(io_e_list)}
        for rname, mat in [("bm25", s_bm25), ("dense", s_dense), ("cross", s_cross)]:
            r_stats = {}
            for k in (10, 20, 50):
                kk = min(k, ds.num_tools)
                raw_hits = 0
                clo_hits = 0
                for i, q in enumerate(queries):
                    top_idx = np.argpartition(mat[i], -kk)[-kk:]
                    raw_mask = np.zeros(ds.num_tools, dtype=bool)
                    raw_mask[top_idx] = True
                    need = q.needed_indices
                    if np.all(raw_mask[need]):
                        raw_hits += 1
                    clo_mask = g_io.ancestors(top_idx)
                    if np.all(clo_mask[need]):
                        clo_hits += 1
                r_stats[f"top{k}_raw_recall"] = raw_hits / len(queries)
                r_stats[f"top{k}_gio_recall"] = clo_hits / len(queries)
            stats[rname] = r_stats
            print(
                f"  {rname:5s} | top10_raw={r_stats['top10_raw_recall']:.3f} top10_Gio={r_stats['top10_gio_recall']:.3f} "
                f"| top50_raw={r_stats['top50_raw_recall']:.3f} top50_Gio={r_stats['top50_gio_recall']:.3f}",
                flush=True,
            )
        summary[slug] = stats
        print(f"  saved cache in {time.time() - t_ds:.1f}s", flush=True)

    (CACHE_DIR / "cache_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nAll scores cached in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
