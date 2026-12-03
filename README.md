# Calibrate the Toolbox: Online Risk Control for Dependency-Closed Tool Routing Under Censored Feedback

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: 19/19 Passing](https://img.shields.io/badge/tests-19%2F19%20passing-brightgreen.svg)](tests/)
[![Benchmarks: 5 Suites + MCP--Drift](https://img.shields.io/badge/benchmarks-5%20MCP%20Suites%20%2B%20MCP--Drift-purple.svg)](data/mcp_drift/)

An online conformal risk-control routing layer for large Model Context Protocol (MCP) tool catalogs (`100–622+` tools) with an interpretable chain-miss risk dial $\alpha \in (0, 1)$, graph-invariant dependency closure, and single-audit full-curve calibration under production censoring.

<p align="center">
  <img src="results/fig1_overview.png" alt="Audit Once, Calibrate Everywhere Overview" width="96%"/>
</p>

---

## 🌟 Overview & Key Findings

Tool-using LLM agents connected to real MCP ecosystems face full catalog prompts up to **228,580 tokens** (ToolHop, $V=622$), exceeding compact local model windows while fixed top-$k$ retrievers silently drop prerequisite utilities deep in the retrieval tail. Worse, production logs only yield **censored feedback** (success hides near-misses; failure confounds missing tools with intrinsic LLM mistakes) while server schemas drift over time.

Across **5 public multi-tool / MCP benchmarks** (**TaskBench-Pooled**, **ToolHop**, **BFCL-MultiTurn**, **LiveMCPBench**, **MCP-Bench**), **7 standalone `MCP-Drift` suites**, and **224 live `Qwen2.5-7B-Instruct-4bit` episodes**, this repository establishes:

1. **Graph-Invariant Linear-Time Closure:** Propagating scores over any working dependency graph $G$ ($O(|V|+|E|)$ Tarjan SCC + reverse-topological DP, or $O((|V|+|E|)\log|V|)$ weighted reversed Dijkstra) forms a strictly nested candidate family whose coverage risk holds for *any* working graph—under $10\%\text{--}50\%$ edge deletions and spurious additions across 100 splits/benchmark, empirical miss remains $\le 0.1006$ at $\alpha = 0.10$.
2. **Audit Once, Calibrate Everywhere (Net Savings $\ge 30\%$ on 4/5 Benchmarks):** Auditing a small fraction $p_t \ge p_{\min}=0.06$ on a generous superset reveals the entire threshold-loss curve from a single run. Including full audit superset tokens, Curve-Tracked ACI cuts net amortized tokens by **34.6%** (TaskBench), **21.7%** (ToolHop), **48.5%** (BFCL-MultiTurn), **31.9%** (LiveMCPBench), and **39.6%** (MCP-Bench) at equal miss vs. Strong Dense fixed-$k$—whereas Pointwise IPW-ACI violates $\alpha=0.10$ on 3/5 benchmarks (`0.114`, `0.118`, `0.152`).
3. **Sub-Millisecond Overhead & High Audit Break-Even:** Graph propagation runs in **0.01–0.30 ms/query** and full online router steps take **0.05–0.50 ms/query** across $V=103\text{--}622$. Net savings remain strictly positive up to **40.1%–100%** audit rates (retaining $\ge 30\%$ savings up to `p=33.4%` on BFCL and `34.3%` on MCP-Bench).
4. **Drift Resilience & Jump-Adaptation Separation:** Schema-hash drift triggers and variance-proportional scheduling cut BFCL combined-drift peak overshoot from `0.160` (Fixed Offline CRC) to `0.112` (`0.074` overall miss), while under an abrupt $\Delta_\tau = 0.50$ shift Curve-Tracked ACI recovers in **0.4–5.7 rounds** across all $\eta \in [0.002, 0.060]$ (**46.8$\times$ faster** than Pointwise IPW-ACI's `220.0` rounds at $\eta=0.002$).
5. **End-to-End Open-Weight 7B Validation (`Qwen2.5-7B-Instruct-4bit`):** On TaskBench-Pooled and BFCL-MultiTurn, our router reduces live prefill BPE tokens by **3.7$\times$–6.9$\times$** and latency by **3.5$\times$–5.6$\times$** vs. Full Context while beating Full-Context Exact Match (**0.667 vs. 0.458** on TaskBench; **0.312 vs. 0.250** on BFCL). Removing dependency closure inflates BFCL conformal sets by **2.74$\times$** (`7,493` vs. `2,730` BPE tokens).
6. **Doubly-Robust Control Variates, Extensions, & Server Parity:** Mode-B post-telemetry control variates cut conditional IPW variance by **58.5%–68.8%** across all 5 benchmarks; fractional loss control, zero-label self-bootstrapping (`+0.7% -> +45.9%` net savings on MCP-Bench), and hierarchical Mondrian shifts (`0.404 -> 0.327` top-20% worst-server tail miss across `69` LiveMCPBench servers) all preserve calibration.

---

## 📊 Summary of Benchmark Results

### 1. Offline & Online Risk Control ($p = 0.06$, $\alpha = 0.10$) vs. Equal-Miss Strong Dense Fixed-$k$

| Benchmark | $V$ | Full Catalog Tok | Offline Miss | Offline Tok | Online Mode-A Miss | Online Net Tok (w/ Audits) | Equal-Miss Fixed-$k$ Tok | Net Token Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TaskBench-Pooled** | 103 | 5,788 | 0.095 | 1,278 | 0.071 | 1,816 | 2,774 | **34.6%** |
| **ToolHop** | 622 | 228,580 | 0.096 | 88,699 | 0.087 | 108,537 | 138,589 | **21.7%** |
| **BFCL-MultiTurn** | 153 | 28,684 | 0.109 | 4,012 | 0.082 | 8,034 | 15,599 | **48.5%** |
| **LiveMCPBench** | 525 | 106,958 | 0.082 | 47,520 | 0.060 | 55,861 | 82,081 | **31.9%** |
| **MCP-Bench** | 298 | 34,326 | 0.097 | 14,203 | 0.088 | 17,129 | 28,346 | **39.6%** |

### 2. End-to-End 7B Execution (`Qwen2.5-7B-Instruct-4bit`, MLX Prefix KV Cache)

| Benchmark | Policy | Exact Match | Chain F1 / Recall | Prefill BPE Tok | Latency (s) | Avg Tools | Th. Miss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TaskBench ($N=24$)** | Full Context ($V=103$) | 0.458 | 0.651 | 8,125 | 26.0 | 103.0 | 0.000 |
| **TaskBench ($N=24$)** | Fixed Top-15 | 0.625 | **0.708** | 1,297 | 5.9 | 15.0 | 0.167 *(violates)* |
| **TaskBench ($N=24$)** | No-Closure CRC | 0.542 | 0.669 | 1,936 | 7.4 | 24.1 | 0.125 |
| **TaskBench ($N=24$)** | **Ours Mode A ($\alpha=0.10$)** | 0.625 | 0.703 | 1,805 | 7.4 | 22.0 | **0.042** |
| **TaskBench ($N=24$)** | **Ours Mode B (+Escape)** | **0.667** | 0.692 | 2,196 | 8.5 | 22.0 | **0.042** |
| **BFCL-MT ($N=16$)** | Full Context ($V=153$) | 0.250 | 0.804 | 18,922 | 73.0 | 153.0 | 0.000 |
| **BFCL-MT ($N=16$)** | Fixed Top-15 | 0.188 | 0.800 | 2,429 | 11.2 | 15.0 | 0.562 *(violates)* |
| **BFCL-MT ($N=16$)** | No-Closure CRC | 0.250 | 0.811 | 7,493 | 27.5 | 55.0 | 0.125 |
| **BFCL-MT ($N=16$)** | **Ours Mode A ($\alpha=0.10$)** | **0.312** | 0.841 | 2,730 | 13.1 | 17.2 | 0.125 |
| **BFCL-MT ($N=16$)** | **Ours Mode B (+Escape)** | **0.312** | **0.856** | 3,384 | 14.5 | 17.2 | 0.125 |
| **ToolHop ($N=8$)** | Fixed Top-20 / Top-60 | 0.000 / 0.000 | 0.104 / **0.198** | 3,668 / 10,151 | 21.5 / 48.0 | 20.0 / 60.0 | 1.000 / 0.625 |
| **ToolHop ($N=8$)** | **Ours Mode A ($\alpha=0.25$)** | **0.125** | 0.135 | 20,166 | 84.0 | 120.8 | **0.250** |

---

## 🚀 Quick Start & Reproducibility

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/sohanreddy5/calibrate-the-toolbox.git
cd calibrate-the-toolbox

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

*(For live local 7B inference on Apple Silicon, also install `pip install -e ".[llm]"`.)*

### 2. Execute Verification Unit Tests
```bash
# Run all 19 verification tests (16 core unit tests + 3 benchmark loader/harness tests when data is downloaded)
pytest -v
```

### 3. Reproduce All Experiments & Generate Figures
```bash
# Master end-to-end reproduction script (Steps 1-7; add --with-llm for live Qwen2.5-7B runs)
bash scripts/reproduce_all.sh

# Or run individual pipeline stages:
PYTHONPATH=src:. python scripts/run_week1_killcheck.py          # Synthetic environment & kill-check
python scripts/download_benchmarks.py                           # Download 5 real benchmarks into data/
PYTHONPATH=src:. python scripts/cache_real_scores.py            # Pre-compute BM25/BGE/Cross-Encoder scores
PYTHONPATH=src:. python scripts/run_week2_real_benchmarks.py    # 5-benchmark Pareto, validity, & TaskBench drift
PYTHONPATH=src:. python scripts/export_mcp_drift.py             # Build standalone data/mcp_drift/ release
PYTHONPATH=src:. python scripts/run_week3_studies.py            # Fractional loss, self-bootstrapping, Mode-B escape
PYTHONPATH=src:. python scripts/run_week4_ablations.py          # 7 routers, 10%-50% corruption, CV, 69-srv Mondrian
PYTHONPATH=src:. python scripts/run_week5_6_cost_and_scaling.py # Micro-latency, break-even, cost, Thm-4 separation
PYTHONPATH=src:. python scripts/run_week3_llm_pilot.py          # Optional: Qwen2.5-7B-Instruct-4bit live agent runs
```

---

## 📁 Repository Structure

```
calibrate-the-toolbox/
├── LICENSE                                  # MIT License
├── pyproject.toml                           # Package metadata & optional extras (benchmarks, llm, dev)
├── requirements.txt                         # Core & benchmark Python dependencies
├── README.md
├── src/calibrate_toolbox/
│   ├── graph.py                             # Tarjan SCC DP & weighted reversed Dijkstra score propagation
│   ├── offline_crc.py                       # Finite-sample offline CRC (chain & fractional)
│   ├── online_router.py                     # Curve-Tracked ACI, Mode A/B IPW-DR, drift trigger, Mondrian shifts
│   ├── adaptive_scorer.py                   # Bidirectional workflow graphs & logit Bayes-Hazard scoring
│   ├── graph_builder.py                     # Schema I/O & causal empirical co-occurrence graph builders
│   ├── routers.py                           # BM25, BGE dense, cross-encoder, & hybrid tool retrievers
│   ├── baselines.py                         # Fixed top-k, Adaptive-k, and uncalibrated dependency baselines
│   ├── benchmarks.py                        # Loaders for TaskBench, ToolHop, BFCL-MT, LiveMCPBench, MCP-Bench
│   ├── mcp_drift.py                         # Schema mutation engine, hash tracking, & drift suite serializer
│   ├── agent_harness.py                     # MLX Qwen2.5-7B prefix-cached harness & Python sandbox executor
│   └── sim_env.py                           # Streaming MCP benchmark simulator for controlled theory checks
├── data/mcp_drift/                          # 7 standalone compressed MCP-Drift suites (.npz + manifest.json)
├── scripts/
│   ├── reproduce_all.sh                     # Master 7-step reproduction script
│   ├── download_benchmarks.py               # Automated benchmark downloader
│   ├── cache_real_scores.py                 # Retriever & cross-encoder score cache builder
│   ├── export_mcp_drift.py                  # Standalone MCP-Drift generator
│   ├── run_week1_killcheck.py               # Synthetic kill-check & theory plots
│   ├── run_week2_real_benchmarks.py         # Real-benchmark validity, Pareto, economics, & drift
│   ├── run_week3_studies.py                 # Thm-3 optimal schedule, fractional, self-bootstrapping, Mode-B
│   ├── run_week3_llm_pilot.py               # Live Qwen2.5-7B agent execution across TaskBench/BFCL/ToolHop
│   ├── run_week4_ablations.py               # 7-router, graph corruption, CV, Mondrian, & scorecard ablations
│   └── run_week5_6_cost_and_scaling.py      # Micro-latency, audit break-even, USD cost, & Thm-4 eta sweep
├── tests/
│   ├── test_core.py                         # 18 unit tests covering closure DP, invariants, drift, & harness
│   └── test_benchmarks_smoke.py             # Smoke test validating all 5 real benchmark loaders
└── results/                                 # Saved summary JSONs & benchmark figures (fig1–fig11)
```

---

## 📜 Citation & License

If you find this codebase, conformal routing layer, or `MCP-Drift` benchmark useful, please cite:

```bibtex
@article{mandala2026calibrate,
  title={Calibrate the Toolbox: Online Risk Control for Dependency-Closed Tool Routing Under Censored Feedback},
  author={Mandala, Sohan Reddy},
  year={2026}
}
```

Released under the [MIT License](LICENSE).
