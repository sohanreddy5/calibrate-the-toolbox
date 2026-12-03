"""Unified loaders for TaskBench, ToolHop, BFCL v4 Multi-Turn, LiveMCPBench, and MCP-Bench."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


@dataclass
class BenchmarkQuery:
    query_id: str
    query_text: str
    needed_indices: np.ndarray
    gold_edges: List[Tuple[int, int]]
    primary_server: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkDataset:
    name: str
    tool_names: List[str]
    tool_servers: np.ndarray
    server_names: List[str]
    tool_texts: List[str]
    tool_tokens: np.ndarray
    tool_io_inputs: List[str]
    tool_io_outputs: List[str]
    queries: List[BenchmarkQuery]
    domain_graph_edges: Optional[List[Tuple[int, int]]] = None

    @property
    def num_tools(self) -> int:
        return len(self.tool_names)

    def needed_mask(self, query: BenchmarkQuery) -> np.ndarray:
        mask = np.zeros(self.num_tools, dtype=bool)
        if query.needed_indices.size > 0:
            mask[query.needed_indices] = True
        return mask


def _estimate_schema_tokens(schema_obj: Any) -> float:
    raw = json.dumps(schema_obj, ensure_ascii=False)
    return float(max(32.0, len(raw) / 3.8))


def load_taskbench(
    domain: str = "pooled",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> BenchmarkDataset:
    """Load TaskBench ('huggingface', 'multimedia', 'dailylifeapis', or 'pooled')."""
    tb_dir = data_dir / "taskbench"
    if domain == "pooled":
        doms = ["data_dailylifeapis", "data_huggingface", "data_multimedia"]
    else:
        doms = [domain if domain.startswith("data_") else f"data_{domain}"]

    tool_names: List[str] = []
    tool_servers_list: List[int] = []
    server_names: List[str] = []
    tool_texts: List[str] = []
    tool_tokens_list: List[float] = []
    tool_io_in: List[str] = []
    tool_io_out: List[str] = []
    domain_edges: List[Tuple[int, int]] = []
    tool_lookup: Dict[Tuple[int, str], int] = {}
    alias_lookup: Dict[Tuple[int, str], int] = {}
    queries: List[BenchmarkQuery] = []

    def _norm(s: Any) -> str:
        return re.sub(r"[^a-z0-9]", "", str(s).lower())

    for srv_id, dom in enumerate(doms):
        dom_short = dom.replace("data_", "")
        server_names.append(dom_short)
        td = json.loads((tb_dir / dom / "tool_desc.json").read_text())
        gd = json.loads((tb_dir / dom / "graph_desc.json").read_text())

        for node in td["nodes"]:
            tid = len(tool_names)
            tname = node["id"]
            tool_lookup[(srv_id, tname)] = tid
            alias_lookup[(srv_id, _norm(tname))] = tid
            tool_names.append(f"{dom_short}::{tname}" if len(doms) > 1 else tname)
            tool_servers_list.append(srv_id)

            params = node.get("parameters", [])
            in_types = node.get("input-type", [])
            out_types = node.get("output-type", [])
            param_txt = ", ".join(
                f"{p.get('name', '')} ({p.get('type', '')}): {p.get('desc', '')}"
                if isinstance(p, dict)
                else str(p)
                for p in params
            )
            desc = node.get("desc", "")
            text = f"{dom_short} :: {tname}\n{desc}"
            if in_types:
                text += f"\nInputs: {', '.join(in_types)}"
            if out_types:
                text += f"\nOutputs: {', '.join(out_types)}"
            if param_txt:
                text += f"\nParameters: {param_txt}"

            tool_texts.append(text)
            tool_tokens_list.append(_estimate_schema_tokens(node))
            io_in_str = " ".join(in_types) + " " + param_txt
            io_out_str = (" ".join(out_types) + " " + tname + " " + desc[:160]).strip()
            tool_io_in.append(io_in_str.strip() or desc[:160])
            tool_io_out.append(io_out_str)

        # Keep domain graph edges ONLY when non-complete (huggingface & multimedia)
        if dom != "data_dailylifeapis":
            for link in gd["links"]:
                u_k = (srv_id, link["source"])
                v_k = (srv_id, link["target"])
                if u_k in tool_lookup and v_k in tool_lookup:
                    domain_edges.append((tool_lookup[u_k], tool_lookup[v_k]))

        lines = (tb_dir / dom / "data.json").read_text().splitlines()
        for row_idx, line in enumerate(lines):
            if not line.strip():
                continue
            item = json.loads(line)
            tn = item.get("tool_nodes", [])
            if isinstance(tn, str):
                tn = json.loads(tn)
            tl = item.get("tool_links", [])
            if isinstance(tl, str):
                tl = json.loads(tl)

            def _resolve_tb(name_val: Any, node_seq: Sequence[Optional[int]]) -> Optional[int]:
                if name_val is None or name_val == "":
                    return None
                if isinstance(name_val, int):
                    return node_seq[name_val] if 0 <= name_val < len(node_seq) else None
                if isinstance(name_val, str) and name_val.isdigit():
                    idx_v = int(name_val)
                    if 0 <= idx_v < len(node_seq):
                        return node_seq[idx_v]
                sval = str(name_val)
                if (srv_id, sval) in tool_lookup:
                    return tool_lookup[(srv_id, sval)]
                return alias_lookup.get((srv_id, _norm(sval)))

            row_node_ids: List[Optional[int]] = []
            needed_ids: List[int] = []
            for n_obj in tn:
                if isinstance(n_obj, dict):
                    t_key = n_obj.get("task") or n_obj.get("tool") or n_obj.get("function") or n_obj.get("id")
                else:
                    t_key = str(n_obj)
                tid_resolved = _resolve_tb(t_key, ())
                row_node_ids.append(tid_resolved)
                if tid_resolved is not None:
                    needed_ids.append(tid_resolved)
            needed_arr = np.array(sorted(set(needed_ids)), dtype=np.int64)
            if needed_arr.size == 0:
                continue

            q_edges = []
            for e_obj in tl:
                if isinstance(e_obj, dict):
                    u_res = _resolve_tb(e_obj.get("source"), row_node_ids)
                    v_res = _resolve_tb(e_obj.get("target"), row_node_ids)
                    if u_res is not None and v_res is not None and u_res != v_res:
                        q_edges.append((u_res, v_res))

            queries.append(
                BenchmarkQuery(
                    query_id=f"{dom_short}_{item.get('id', row_idx)}",
                    query_text=item["instruction"],
                    needed_indices=needed_arr,
                    gold_edges=q_edges,
                    primary_server=srv_id,
                    metadata={"type": item.get("type", "unknown"), "domain": dom_short},
                )
            )

    return BenchmarkDataset(
        name=f"TaskBench-{domain}",
        tool_names=tool_names,
        tool_servers=np.asarray(tool_servers_list, dtype=np.int64),
        server_names=server_names,
        tool_texts=tool_texts,
        tool_tokens=np.asarray(tool_tokens_list, dtype=np.float64),
        tool_io_inputs=tool_io_in,
        tool_io_outputs=tool_io_out,
        queries=queries,
        domain_graph_edges=domain_edges or None,
    )


def load_toolhop(data_dir: Path = DEFAULT_DATA_DIR) -> BenchmarkDataset:
    """Load ToolHop (622 canonical shared tools across 995 multi-hop queries)."""
    raw = json.loads((data_dir / "toolhop" / "ToolHop.json").read_text())

    canon_tools: Dict[str, Dict[str, Any]] = {}
    canon_domain: Dict[str, str] = {}
    all_domains = set()
    for item in raw:
        dom = str(item.get("domain", "general")).strip().lower()
        all_domains.add(dom)
        for t in item.get("tools", {}).values():
            name = t["name"]
            if name not in canon_tools:
                canon_tools[name] = t
                canon_domain[name] = dom

    tool_names = sorted(canon_tools.keys())
    name_to_id = {n: i for i, n in enumerate(tool_names)}
    domain_list = sorted(all_domains | set(canon_domain.values()))
    dom_to_id = {d: i for i, d in enumerate(domain_list)}

    tool_servers = np.array([dom_to_id[canon_domain[n]] for n in tool_names], dtype=np.int64)
    tool_texts: List[str] = []
    tool_tokens = np.empty(len(tool_names), dtype=np.float64)
    tool_io_in: List[str] = []
    tool_io_out: List[str] = []

    for i, name in enumerate(tool_names):
        t = canon_tools[name]
        desc = t.get("description", "")
        props = t.get("parameters", {}).get("properties", {})
        param_txt = ", ".join(
            f"{pn}: {pv.get('description', pv.get('type', ''))}"
            for pn, pv in props.items()
            if isinstance(pv, dict)
        )
        text = f"{canon_domain[name]} :: {name}\n{desc}\nParameters: {param_txt}"
        tool_texts.append(text)
        tool_tokens[i] = _estimate_schema_tokens(t)
        tool_io_in.append(" ".join(props.keys()) + " " + param_txt[:160])
        tool_io_out.append(f"{name.replace('_', ' ')}: {desc[:180]}")

    queries: List[BenchmarkQuery] = []
    for item in raw:
        sub_qs = list(item.get("sub_task", {}).keys())
        tools_dict = item.get("tools", {})
        seq_ids: List[int] = []
        for sq in sub_qs:
            if sq in tools_dict:
                tname = tools_dict[sq]["name"]
                if tname in name_to_id:
                    seq_ids.append(name_to_id[tname])
        if not seq_ids:
            for t in tools_dict.values():
                if t["name"] in name_to_id:
                    seq_ids.append(name_to_id[t["name"]])

        needed_arr = np.array(sorted(set(seq_ids)), dtype=np.int64)
        if needed_arr.size == 0:
            continue
        q_edges = [(u, v) for u, v in zip(seq_ids, seq_ids[1:]) if u != v]
        dom = str(item.get("domain", "general")).strip().lower()
        queries.append(
            BenchmarkQuery(
                query_id=f"toolhop_{item['id']}",
                query_text=item["question"],
                needed_indices=needed_arr,
                gold_edges=q_edges,
                primary_server=dom_to_id[dom],
                metadata={"domain": dom, "num_hops": len(seq_ids)},
            )
        )

    return BenchmarkDataset(
        name="ToolHop",
        tool_names=tool_names,
        tool_servers=tool_servers,
        server_names=domain_list,
        tool_texts=tool_texts,
        tool_tokens=tool_tokens,
        tool_io_inputs=tool_io_in,
        tool_io_outputs=tool_io_out,
        queries=queries,
    )


def load_bfcl_multiturn(
    splits: Sequence[str] = ("base", "long_context", "miss_param"),
    data_dir: Path = DEFAULT_DATA_DIR,
) -> BenchmarkDataset:
    """Load BFCL v4 Multi-Turn (153 tools across 12 API servers)."""
    bfcl_dir = data_dir / "bfcl"
    func_dir = bfcl_dir / "multi_turn_func_doc"

    tool_names: List[str] = []
    tool_servers_list: List[int] = []
    server_names: List[str] = []
    tool_texts: List[str] = []
    tool_tokens_list: List[float] = []
    tool_io_in: List[str] = []
    tool_io_out: List[str] = []
    name_to_id: Dict[str, int] = {}

    for srv_id, fpath in enumerate(sorted(func_dir.glob("*.json"))):
        srv = fpath.stem
        server_names.append(srv)
        for line in fpath.read_text().splitlines():
            if not line.strip():
                continue
            fn = json.loads(line)
            fname = fn["name"]
            if fname in name_to_id:
                continue
            tid = len(tool_names)
            name_to_id[fname] = tid
            tool_names.append(fname)
            tool_servers_list.append(srv_id)

            desc = fn.get("description", "")
            props = fn.get("parameters", {}).get("properties", {})
            param_txt = ", ".join(
                f"{pn} ({pv.get('type', '')}): {pv.get('description', '')}"
                for pn, pv in props.items()
                if isinstance(pv, dict)
            )
            resp = fn.get("response", {})
            resp_txt = json.dumps(resp) if resp else ""
            text = f"{srv} :: {fname}\n{desc}\nParameters: {param_txt}"
            tool_texts.append(text)
            tool_tokens_list.append(_estimate_schema_tokens(fn))
            tool_io_in.append(" ".join(props.keys()) + " " + param_txt[:160])
            tool_io_out.append(f"{fname.replace('_', ' ')} {desc[:150]} {resp_txt[:120]}".strip())

    queries: List[BenchmarkQuery] = []
    for split in splits:
        q_path = bfcl_dir / f"BFCL_v4_multi_turn_{split}.json"
        a_path = bfcl_dir / "possible_answer" / f"BFCL_v4_multi_turn_{split}.json"
        q_rows = [json.loads(l) for l in q_path.read_text().splitlines() if l.strip()]
        a_rows = [json.loads(l) for l in a_path.read_text().splitlines() if l.strip()]
        a_map = {r["id"]: r for r in a_rows}

        for q in q_rows:
            ans = a_map.get(q["id"])
            if ans is None:
                continue
            # Concatenate all user turn texts
            user_turns = []
            for turn in q.get("question", []):
                for msg in turn:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        user_turns.append(msg.get("content", ""))
            q_text = "\n".join(user_turns).strip()

            seq_ids: List[int] = []
            for turn_calls in ans.get("ground_truth", []):
                for call_str in turn_calls:
                    cname = call_str.split("(", 1)[0].strip()
                    if cname in name_to_id:
                        seq_ids.append(name_to_id[cname])
            needed_arr = np.array(sorted(set(seq_ids)), dtype=np.int64)
            if needed_arr.size == 0:
                continue
            q_edges = [(u, v) for u, v in zip(seq_ids, seq_ids[1:]) if u != v]
            primary_srv = int(tool_servers_list[seq_ids[0]])
            queries.append(
                BenchmarkQuery(
                    query_id=q["id"],
                    query_text=q_text,
                    needed_indices=needed_arr,
                    gold_edges=q_edges,
                    primary_server=primary_srv,
                    metadata={"split": split, "turns": len(q.get("question", []))},
                )
            )

    return BenchmarkDataset(
        name="BFCL-MultiTurn",
        tool_names=tool_names,
        tool_servers=np.asarray(tool_servers_list, dtype=np.int64),
        server_names=server_names,
        tool_texts=tool_texts,
        tool_tokens=np.asarray(tool_tokens_list, dtype=np.float64),
        tool_io_inputs=tool_io_in,
        tool_io_outputs=tool_io_out,
        queries=queries,
    )


def load_livemcpbench(data_dir: Path = DEFAULT_DATA_DIR) -> BenchmarkDataset:
    """Load LiveMCPBench (525 MCP tools across 69 servers, annotated multi-step tasks)."""
    lm_dir = data_dir / "livemcpbench"
    raw_tools = json.loads((lm_dir / "tools.json").read_text())
    raw_ann = json.loads((lm_dir / "all_annotations.json").read_text())

    tool_names: List[str] = []
    tool_servers_list: List[int] = []
    server_names: List[str] = []
    tool_texts: List[str] = []
    tool_tokens_list: List[float] = []
    tool_io_in: List[str] = []
    tool_io_out: List[str] = []

    bare_to_ids: Dict[str, List[int]] = {}
    srv_name_to_id: Dict[str, int] = {}

    for entry in raw_tools:
        for sname, sblock in entry.get("tools", {}).items():
            if sname not in srv_name_to_id:
                srv_name_to_id[sname] = len(server_names)
                server_names.append(sname)
            srv_id = srv_name_to_id[sname]
            for t in sblock.get("tools", []):
                tid = len(tool_names)
                tname = t["name"]
                tool_names.append(f"{sname}::{tname}")
                tool_servers_list.append(srv_id)
                bare_to_ids.setdefault(tname, []).append(tid)

                desc = t.get("description") or ""
                schema_in = t.get("inputSchema") or {}
                props = (schema_in.get("properties") if isinstance(schema_in, dict) else {}) or {}
                param_txt = ", ".join(
                    f"{pn} ({pv.get('type', '')}): {pv.get('description', '')}"
                    for pn, pv in props.items()
                    if isinstance(pv, dict)
                )
                text = f"{sname} :: {tname}\n{desc}\nParameters: {param_txt}"
                tool_texts.append(text)
                tool_tokens_list.append(_estimate_schema_tokens(t))
                tool_io_in.append(" ".join(props.keys()) + " " + param_txt[:160])
                tool_io_out.append(f"{tname.replace('_', ' ').replace('-', ' ')} {desc[:180]}")

    queries: List[BenchmarkQuery] = []
    for a in raw_ann:
        raw_step_tools = a.get("Annotator Metadata", {}).get("Tools", "")
        parsed_names = []
        for line in raw_step_tools.splitlines():
            m = re.match(r"^\s*\d+\.\s*([A-Za-z0-9_.\-:]+)", line)
            if m:
                parsed_names.append(m.group(1))
        if not parsed_names:
            continue
        if not all(n in bare_to_ids for n in parsed_names):
            continue

        seq_ids = [bare_to_ids[n][0] for n in parsed_names]
        needed_arr = np.array(sorted(set(seq_ids)), dtype=np.int64)
        q_edges = [(u, v) for u, v in zip(seq_ids, seq_ids[1:]) if u != v]
        queries.append(
            BenchmarkQuery(
                query_id=a["task_id"],
                query_text=a["Question"],
                needed_indices=needed_arr,
                gold_edges=q_edges,
                primary_server=int(tool_servers_list[seq_ids[0]]),
                metadata={"category": a.get("category", "")},
            )
        )

    return BenchmarkDataset(
        name="LiveMCPBench",
        tool_names=tool_names,
        tool_servers=np.asarray(tool_servers_list, dtype=np.int64),
        server_names=server_names,
        tool_texts=tool_texts,
        tool_tokens=np.asarray(tool_tokens_list, dtype=np.float64),
        tool_io_inputs=tool_io_in,
        tool_io_outputs=tool_io_out,
        queries=queries,
    )


def _extract_mcpbench_server_tools(mcp_dir: Path) -> Tuple[List[str], Dict[str, Dict[str, Dict[str, Any]]]]:
    cmds = json.loads((mcp_dir / "mcp_servers" / "commands.json").read_text())
    server_names = list(cmds.keys())
    srv_tools: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for sname, cfg in cmds.items():
        cwd_rel = cfg.get("cwd", "").lstrip("../")
        srv_path = mcp_dir / "mcp_servers" / cwd_rel
        if not srv_path.exists():
            cands = list((mcp_dir / "mcp_servers").glob(cwd_rel.split("/")[0] + "*"))
            srv_path = cands[0] if cands else srv_path

        found: Dict[str, Dict[str, Any]] = {}
        for p in srv_path.rglob("*.py"):
            if any(skip in p.parts for skip in ("node_modules", "venv", ".venv")):
                continue
            txt = p.read_text(errors="ignore")
            try:
                tree = ast.parse(txt)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        is_tool = any("tool" in ast.unparse(dec).lower() for dec in node.decorator_list)
                        if is_tool:
                            doc = ast.get_docstring(node) or ""
                            args = [a.arg for a in node.args.args if a.arg not in ("self", "ctx")]
                            found[node.name] = {"name": node.name, "desc": doc, "params": args}
            except SyntaxError:
                pass
            for m in re.finditer(
                r'Tool\(\s*name\s*=\s*["\']([A-Za-z0-9_.-]+)["\']\s*,\s*description\s*=\s*["\']([^"\']+)',
                txt,
            ):
                if m.group(1) not in found:
                    found[m.group(1)] = {"name": m.group(1), "desc": m.group(2), "params": []}

        for p in list(srv_path.rglob("*.ts")) + list(srv_path.rglob("*.js")):
            if any(skip in p.parts for skip in ("node_modules", "dist")):
                continue
            txt = p.read_text(errors="ignore")
            # Pattern 1: <obj>.tool("name", "desc", { ... })
            for m in re.finditer(
                r'\w+\.tool\(\s*["\']([A-Za-z0-9_.-]+)["\']\s*,\s*["\']([^"\']*)["\']',
                txt,
            ):
                if m.group(1) not in found:
                    found[m.group(1)] = {"name": m.group(1), "desc": m.group(2), "params": []}
            # Pattern 2: const NAME = "..."; const DESCRIPTION = "...";
            m_const_n = re.search(r'const\s+NAME\s*=\s*["\']([A-Za-z0-9_.-]+)["\']', txt)
            m_const_d = re.search(r'const\s+DESCRIPTION\s*=\s*["\']([^"\']+)["\']', txt)
            if m_const_n:
                tname = m_const_n.group(1)
                tdesc = m_const_d.group(1) if m_const_d else ""
                schema_args = re.findall(r'^\s*([a-zA-Z0-9_]+)\s*:\s*z\.', txt, flags=re.M)
                found[tname] = {"name": tname, "desc": tdesc, "params": schema_args}
            # Pattern 3: public readonly name: string = '...'; public readonly description: string = '...';
            m_cls_n = re.search(r"readonly\s+name[^=]*=\s*['\"]([A-Za-z0-9_.-]+)['\"]", txt)
            m_cls_d = re.search(r"readonly\s+description[^=]*=\s*['\"]([^'\"]+)['\"]", txt)
            if m_cls_n:
                tname = m_cls_n.group(1)
                tdesc = m_cls_d.group(1) if m_cls_d else ""
                found[tname] = {"name": tname, "desc": tdesc, "params": []}
            # Pattern 4: { name: "...", description: "..." | `...` }
            for m in re.finditer(
                r'name:\s*["\']([A-Za-z0-9_.-]+)["\']\s*,\s*(?:\n\s*)?description:\s*["\'`]([^"\'`]+)',
                txt,
            ):
                tname = m.group(1)
                if tname not in ("slop", "math") and tname not in found:
                    found[tname] = {"name": tname, "desc": m.group(2), "params": []}

        srv_tools[sname] = found
    return server_names, srv_tools


def load_mcpbench(data_dir: Path = DEFAULT_DATA_DIR) -> BenchmarkDataset:
    """Load Accenture MCP-Bench (28 MCP servers, 104 tasks with fuzzy_description)."""
    mcp_dir = data_dir / "mcp_bench_repo"
    server_names, srv_tools = _extract_mcpbench_server_tools(mcp_dir)

    tool_names: List[str] = []
    tool_servers_list: List[int] = []
    tool_texts: List[str] = []
    tool_tokens_list: List[float] = []
    tool_io_in: List[str] = []
    tool_io_out: List[str] = []
    lookup: Dict[Tuple[str, str], int] = {}
    bare_lookup: Dict[str, List[int]] = {}

    for srv_id, sname in enumerate(server_names):
        for tname, tinfo in sorted(srv_tools[sname].items()):
            tid = len(tool_names)
            tool_names.append(f"{sname}::{tname}")
            tool_servers_list.append(srv_id)
            lookup[(sname, tname)] = tid
            bare_lookup.setdefault(tname, []).append(tid)

            desc = tinfo.get("desc", "")
            params = tinfo.get("params", [])
            param_txt = ", ".join(params)
            text = f"{sname} :: {tname}\n{desc}"
            if param_txt:
                text += f"\nParameters: {param_txt}"
            tool_texts.append(text)
            tool_tokens_list.append(_estimate_schema_tokens(tinfo))
            tool_io_in.append(param_txt or desc[:140])
            tool_io_out.append(f"{tname.replace('_', ' ').replace('-', ' ')} {desc[:180]}")

    srv_alias = {s.lower(): s for s in server_names}
    queries: List[BenchmarkQuery] = []
    task_files = (
        ("single", "mcpbench_tasks_single_runner_format.json"),
        ("2server", "mcpbench_tasks_multi_2server_runner_format.json"),
        ("3server", "mcpbench_tasks_multi_3server_runner_format.json"),
    )
    for tag, fname in task_files:
        obj = json.loads((mcp_dir / "tasks" / fname).read_text())
        for grp in obj.get("server_tasks", []):
            grp_servers = [s.strip() for s in grp["server_name"].split("+")]
            for t in grp.get("tasks", []):
                tdesc = t.get("task_description", "")
                fdesc = t.get("fuzzy_description", "").strip()
                if not fdesc:
                    continue

                # Extract ordered tool mentions in task_description
                seq_ids: List[int] = []
                # First match explicit Server:tool_name in order of appearance
                positions: List[Tuple[int, int]] = []
                for sname in grp_servers:
                    canon_s = srv_alias.get(sname.lower(), sname)
                    for tname in srv_tools.get(canon_s, {}):
                        # Match Server:tool or standalone tool word boundary in task_description or dependency_analysis
                        pat = rf"(?:{re.escape(canon_s)}\s*:\s*)?\b{re.escape(tname)}\b"
                        search_blob = tdesc + "\n" + str(t.get("dependency_analysis", ""))
                        for m in re.finditer(pat, search_blob):
                            positions.append((m.start(), lookup[(canon_s, tname)]))
                positions.sort(key=lambda x: x[0])
                for _, tid in positions:
                    if not seq_ids or seq_ids[-1] != tid:
                        seq_ids.append(tid)

                needed_arr = np.array(sorted(set(seq_ids)), dtype=np.int64)
                if needed_arr.size == 0:
                    continue
                q_edges = [(u, v) for u, v in zip(seq_ids, seq_ids[1:]) if u != v]
                queries.append(
                    BenchmarkQuery(
                        query_id=t["task_id"],
                        query_text=fdesc,
                        needed_indices=needed_arr,
                        gold_edges=q_edges,
                        primary_server=int(tool_servers_list[seq_ids[0]]),
                        metadata={"split": tag, "servers": grp_servers},
                    )
                )

    return BenchmarkDataset(
        name="MCP-Bench",
        tool_names=tool_names,
        tool_servers=np.asarray(tool_servers_list, dtype=np.int64),
        server_names=server_names,
        tool_texts=tool_texts,
        tool_tokens=np.asarray(tool_tokens_list, dtype=np.float64),
        tool_io_inputs=tool_io_in,
        tool_io_outputs=tool_io_out,
        queries=queries,
    )
