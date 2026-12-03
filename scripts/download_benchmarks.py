"""Download and verify raw files for TaskBench, ToolHop, MCP-Bench, LiveMCPBench, and BFCL v4."""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  [cached] {dst.relative_to(DATA_DIR)} ({dst.stat().st_size:,} bytes)")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    dst.write_bytes(data)
    print(f"  [saved]  {dst.relative_to(DATA_DIR)} ({len(data):,} bytes)")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Downloading TaskBench (dailylifeapis, huggingface, multimedia)...")
    for dom in ("data_dailylifeapis", "data_huggingface", "data_multimedia"):
        for fname in ("tool_desc.json", "graph_desc.json", "data.json"):
            # data.json for huggingface/multimedia live in microsoft/JARVIS/taskbench; dailylifeapis also on HF
            url = f"https://raw.githubusercontent.com/microsoft/JARVIS/main/taskbench/{dom}/{fname}"
            try:
                download_file(url, DATA_DIR / "taskbench" / dom / fname)
            except Exception as e:
                if dom == "data_dailylifeapis":
                    hf_url = f"https://huggingface.co/datasets/microsoft/Taskbench/resolve/main/{dom}/{fname}"
                    download_file(hf_url, DATA_DIR / "taskbench" / dom / fname)
                else:
                    print(f"  [warn] {dom}/{fname}: {e}")

    print("2. Downloading ToolHop...")
    download_file(
        "https://huggingface.co/datasets/bytedance-research/ToolHop/resolve/main/data/ToolHop.json",
        DATA_DIR / "toolhop" / "ToolHop.json",
    )

    print("3. Downloading LiveMCPBench...")
    download_file(
        "https://raw.githubusercontent.com/icip-cas/LiveMCPBench/main/annotated_data/all_annotations.json",
        DATA_DIR / "livemcpbench" / "all_annotations.json",
    )
    download_file(
        "https://raw.githubusercontent.com/icip-cas/LiveMCPBench/main/tools/LiveMCPTool/tools.json",
        DATA_DIR / "livemcpbench" / "tools.json",
    )

    print("4. Downloading BFCL v4 Multi-Turn + func_docs...")
    bfcl_base = "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data"
    for split in ("base", "long_context", "miss_func", "miss_param"):
        download_file(
            f"{bfcl_base}/BFCL_v4_multi_turn_{split}.json",
            DATA_DIR / "bfcl" / f"BFCL_v4_multi_turn_{split}.json",
        )
        download_file(
            f"{bfcl_base}/possible_answer/BFCL_v4_multi_turn_{split}.json",
            DATA_DIR / "bfcl" / "possible_answer" / f"BFCL_v4_multi_turn_{split}.json",
        )
    func_files = [
        "gorilla_file_system.json",
        "math_api.json",
        "memory_kv.json",
        "memory_rec_sum.json",
        "memory_vector.json",
        "message_api.json",
        "posting_api.json",
        "ticket_api.json",
        "trading_bot.json",
        "travel_booking.json",
        "vehicle_control.json",
        "web_search.json",
    ]
    for ff in func_files:
        download_file(
            f"{bfcl_base}/multi_turn_func_doc/{ff}",
            DATA_DIR / "bfcl" / "multi_turn_func_doc" / ff,
        )

    print("5. Cloning Accenture/mcp-bench (shallow) for tasks + 28 MCP server definitions...")
    mcp_dir = DATA_DIR / "mcp_bench_repo"
    if not mcp_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/Accenture/mcp-bench.git", str(mcp_dir)],
            check=True,
        )
        print(f"  [cloned] {mcp_dir}")
    else:
        print(f"  [cached] {mcp_dir}")


if __name__ == "__main__":
    main()
