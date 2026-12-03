#!/usr/bin/env bash
# ==============================================================================
# Master Reproduction Script for Calibrate the Toolbox
# ==============================================================================

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

WITH_LLM=0
if [[ "${1:-}" == "--with-llm" ]]; then
    WITH_LLM=1
fi

echo "========================================================================"
echo "CALIBRATE THE TOOLBOX: END-TO-END EXECUTION & REPRODUCTION PIPELINE"
echo "Project Root: ${PROJECT_ROOT}"
echo "========================================================================"

# 1. Environment Activation
if [ -d ".venv" ]; then
    source .venv/bin/activate
else
    echo "[!] .venv not found. Using active python3 ($(command -v python3))."
fi

export PYTHONPATH="src:."

# 2. Verification Unit Tests
echo ""
echo "[Step 1/7] Running Automated Test Suite..."
python -m pytest -v tests/

# 3. Synthetic Streaming Verification & Kill-Check
echo ""
echo "[Step 2/7] Running Synthetic Streaming Verification (Week 1 Kill-Check)..."
python -u scripts/run_week1_killcheck.py

# 4. Stage Benchmarks & Retrieval Score Caches (if not already staged)
echo ""
echo "[Step 3/7] Checking Datasets & Cached Retriever Scores..."
if [ ! -d "data/taskbench" ] || [ ! -d "data/toolhop" ] || [ ! -d "data/bfcl" ]; then
    echo "Downloading real multi-tool / MCP benchmarks into data/..."
    python -u scripts/download_benchmarks.py
fi
if [ ! -f "results/scores_cache/taskbench_pooled_scores.npz" ]; then
    echo "Caching BM25 / BGE-small / BGE-large / BGE-m3 / Cross-Encoder scores..."
    python -u scripts/cache_real_scores.py
fi

# 5. Offline Validity, Online Pareto Frontier, & TaskBench Real Drift
echo ""
echo "[Step 4/7] Running 5-Benchmark Offline/Online Pareto & Audit Economics..."
python -u scripts/run_week2_real_benchmarks.py

# 6. Standalone MCP-Drift Suite & Extensions (Fractional, Self-Bootstrapping, Mode B)
echo ""
echo "[Step 5/7] Exporting MCP-Drift Suites & Running Extension Studies..."
python -u scripts/export_mcp_drift.py
python -u scripts/run_week3_studies.py

# 7. Router Tiers, 10%-50% Graph Corruption, CV Variance, & 69-Server Mondrian
echo ""
echo "[Step 6/7] Running Router Tier, Graph Corruption, CV, & Mondrian Ablations..."
python -u scripts/run_week4_ablations.py

# 8. Systems Latency, Break-Even Economics, Cost Accounting, & Jump-Adaptation Sweep
echo ""
echo "[Step 7/7] Running Micro-Latency, Audit Break-Even, & Theorem-4 Separation..."
python -u scripts/run_week5_6_cost_and_scaling.py

if [[ "${WITH_LLM}" -eq 1 ]]; then
    echo ""
    echo "[Optional MLX 7B] Running End-to-End Qwen2.5-7B-Instruct-4bit Agent Episodes..."
    python -u scripts/run_week3_llm_pilot.py --n-tb 24 --n-bfcl 16 --n-th 8
    python -u scripts/run_week4_ablations.py --run-llm-noclosure
fi

echo ""
echo "========================================================================"
echo "[SUCCESS] Pipeline complete! JSON summaries and figures saved under results/"
echo "========================================================================"
