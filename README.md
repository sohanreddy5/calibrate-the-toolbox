# Calibrate the Toolbox

Online Conformal Risk Control for Dependency-Closed Tool Routing Under Censored Feedback.

`calibrate-the-toolbox` wraps any tool retriever (`BM25`, dense embeddings, cross-encoders, or learned hazard scorers) and any working directed dependency graph $G$ with an online conformal risk-control layer exposing a single risk budget $\alpha \in (0, 1)$. Given rare audited runs ($p_t \ge p_{\min}$), nested score propagation over $G$ reconstructs the entire threshold-loss curve from a single audit and drives a Curve-Tracked Adaptive Conformal Inference (ACI) controller with doubly-robust control variates, schema-hash drift triggers, fractional loss support, zero-label self-bootstrapping, and per-server Mondrian shifts.

---

## Repository Layout

- `src/calibrate_toolbox/`:
  - `graph.py`: Tarjan SCC + reverse-topological DP ($O(|V|+|E|)$) and weighted reversed Dijkstra ($O((|V|+|E|)\log|V|)$) score propagation, closure sets, and scalar critical thresholds.
  - `offline_crc.py`: Finite-sample offline conformal risk control calibration (0--1 chain and fractional loss).
  - `online_router.py`: Curve-Tracked ACI router supporting Mode A (pre-execution audits), Mode B (post-telemetry + `request_more_tools` escape hatch), doubly-robust control variates, schema-hash drift scheduling, and Mondrian server shifts.
  - `adaptive_scorer.py`, `graph_builder.py`, `routers.py`, `baselines.py`: Bidirectional causal workflow graphs, logit Bayes-Hazard scorers, retrieval baselines, and Adaptive-$k$.
  - `benchmarks.py` & `mcp_drift.py`: Loaders for TaskBench, ToolHop, BFCL v4 Multi-Turn, LiveMCPBench, MCP-Bench, and the standalone `MCP-Drift` suite (`data/mcp_drift/`).
  - `agent_harness.py` & `sim_env.py`: End-to-end tool-calling agent harness (`MLXChatBackend` with prefix KV cache and sandboxed Python tool execution) + synthetic streaming MCP testbed.
- `data/mcp_drift/`: 7 standalone compressed `.npz` + `manifest.json` drift traces ready to run without downloading external datasets.
- `tests/`: Unit tests (`test_core.py`, `test_benchmarks_smoke.py`).
- `scripts/`: End-to-end verification and reproduction scripts.

---

## Installation

Requires Python 3.11+ (`uv` or standard `venv` + `pip`):

```bash
# Core library + unit tests
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: install retrievers & dense scoring dependencies (TaskBench/ToolHop/BFCL/MCP-Bench evaluation)
pip install -e ".[dev,benchmarks]"

# Optional (Apple Silicon): install local open-weight LLM execution dependencies (Qwen2.5-7B-Instruct-4bit)
pip install -e ".[dev,benchmarks,llm]"
```

---

## How to Execute

### 1. Run Unit Tests

```bash
pytest -v
```

> **Note:** Without raw external datasets downloaded into `data/`, 16 standalone unit tests run and pass (`test_benchmarks_smoke.py` and the two dataset-backed harness tests skip automatically). After running Step 3 below, all 19 tests run and pass.

### 2. Run Synthetic Streaming Verification (No Dataset Download Required)

```bash
PYTHONPATH=src:. python -u scripts/run_week1_killcheck.py
```

Outputs `results/week1_summary.json` and `results/fig1`–`fig4`.

### 3. Download Real Benchmarks & Cache Retriever Scores

Requires `pip install -e ".[dev,benchmarks]"` and `git` / HuggingFace access:

```bash
python -u scripts/download_benchmarks.py
PYTHONPATH=src:. python -u scripts/cache_real_scores.py
```

This stages `taskbench`, `toolhop`, `bfcl`, `livemcpbench`, and `mcp_bench_repo` under `data/` and caches retrieval scores (`BM25`, `bge-small-en-v1.5`, `bge-large-en-v1.5`, `bge-m3`, cross-encoder) under `results/scores_cache/`.

### 4. Run Full Real-Benchmark, Drift, Ablation, & Cost Evaluations

```bash
# Offline validity, online Pareto frontier, audit economics, & real TaskBench drift
PYTHONPATH=src:. python -u scripts/run_week2_real_benchmarks.py

# Export standalone MCP-Drift suites & run fractional, self-bootstrapping, and escape-hatch studies
PYTHONPATH=src:. python -u scripts/export_mcp_drift.py
PYTHONPATH=src:. python -u scripts/run_week3_studies.py

# Router tiers, 10%-50% graph corruption sweeps, control-variate ablations, & 69-server Mondrian parity
PYTHONPATH=src:. python -u scripts/run_week4_ablations.py

# Systems propagation/routing micro-latency, audit break-even, USD cost, & jump-adaptation eta sweep
PYTHONPATH=src:. python -u scripts/run_week5_6_cost_and_scaling.py
```

### 5. Optional: End-to-End 7B Open-Weight Agent Runs (Apple Silicon / MLX)

Requires `pip install -e ".[dev,benchmarks,llm]"` and `mlx-community/Qwen2.5-7B-Instruct-4bit`:

```bash
PYTHONPATH=src:. python -u scripts/run_week3_llm_pilot.py --n-tb 24 --n-bfcl 16 --n-th 8
PYTHONPATH=src:. python -u scripts/run_week4_ablations.py --run-llm-noclosure
```
