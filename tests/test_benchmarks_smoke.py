"""Smoke tests for real benchmark loaders and schema I/O graph construction."""

from pathlib import Path
import numpy as np
import pytest

from calibrate_toolbox.benchmarks import (
    load_bfcl_multiturn,
    load_livemcpbench,
    load_mcpbench,
    load_taskbench,
    load_toolhop,
)
from calibrate_toolbox.graph_builder import build_causal_empirical_graph, build_schema_io_graph


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.skipif(not (DATA_DIR / "taskbench").exists(), reason="Benchmarks not downloaded")
def test_all_five_benchmarks_load_cleanly():
    loaders = [
        lambda: load_taskbench("pooled"),
        load_toolhop,
        load_bfcl_multiturn,
        load_livemcpbench,
        load_mcpbench,
    ]
    for fn in loaders:
        ds = fn()
        assert ds.num_tools > 20
        assert len(ds.queries) >= 50
        assert np.all(ds.tool_tokens > 0)
        for q in ds.queries[:15]:
            assert q.needed_indices.size >= 1
            assert np.all(q.needed_indices < ds.num_tools)

        g_io = build_schema_io_graph(ds, dense_model=None, top_k_in=2, sim_threshold=0.25)
        assert g_io.num_tools == ds.num_tools
        g_emp = build_causal_empirical_graph(ds, train_indices=list(range(min(30, len(ds.queries)))))
        assert g_emp.num_tools == ds.num_tools
