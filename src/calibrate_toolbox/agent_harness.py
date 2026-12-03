"""End-to-end multi-turn open-weight LLM tool-calling agent harness (ToolHop & TaskBench)."""

from __future__ import annotations

import contextlib
import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .benchmarks import DEFAULT_DATA_DIR, BenchmarkDataset

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_FINAL_ANSWER_RE = re.compile(r"(?:FINAL ANSWER|Final Answer)\s*:\s*(.+)", re.IGNORECASE)

REQUEST_MORE_TOOLS_NAME = "request_more_tools"
REQUEST_MORE_TOOLS_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": REQUEST_MORE_TOOLS_NAME,
        "description": (
            "Escape hatch: call this ONLY if a capability needed to solve the user's request is missing "
            "from the currently exposed tools, to fetch additional tools from the registry."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "needed_capability": {
                    "type": "string",
                    "description": "Concise description of the missing tool or action required.",
                }
            },
            "required": ["needed_capability"],
        },
    },
}


def sanitize_fn_name(raw_name: str) -> str:
    """Convert domain::tool into OpenAI/Qwen-safe function identifier."""
    clean = re.sub(r"[^a-zA-Z0-9_-]", "__", raw_name.replace("::", "__"))
    return clean[:64]


def _minify_tool_params(params: Dict[str, Any]) -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    for pk, pv in params.get("properties", {}).items():
        if isinstance(pv, dict):
            d: Dict[str, Any] = {"type": pv.get("type", "string")}
            if "enum" in pv:
                d["enum"] = pv["enum"]
            props[pk] = d
        else:
            props[pk] = {"type": "string"}
    return {"type": "object", "properties": props, "required": params.get("required", [])}


def build_toolhop_schemas_and_executors(
    ds_toolhop: BenchmarkDataset,
    data_dir: Path = DEFAULT_DATA_DIR,
    compact: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Build canonical OpenAI schemas for ToolHop (matching ds_toolhop.tool_names) + per-query metadata."""
    raw = json.loads((data_dir / "toolhop" / "ToolHop.json").read_text())
    canon_schemas: Dict[str, Dict[str, Any]] = {}
    per_query: Dict[str, Dict[str, Any]] = {}

    for item in raw:
        qid = f"toolhop_{item['id']}"
        per_query[qid] = {
            "question": item["question"],
            "answer": str(item.get("answer", "")),
            "sub_task": item.get("sub_task", {}),
            "functions": item.get("functions", []),
        }
        for t in item.get("tools", {}).values():
            tname = t["name"]
            if tname not in canon_schemas:
                params = t.get("parameters", {"type": "object", "properties": {}})
                if compact:
                    params = _minify_tool_params(params)
                canon_schemas[tname] = {
                    "type": "function",
                    "function": {
                        "name": sanitize_fn_name(tname),
                        "description": str(t.get("description", ""))[: (200 if compact else 400)],
                        "parameters": params,
                    },
                }

    schemas_aligned = [canon_schemas[tname] for tname in ds_toolhop.tool_names]
    return schemas_aligned, per_query


def build_taskbench_schemas(
    ds_tb: BenchmarkDataset,
    domain: str = "pooled",
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Build OpenAI JSON tool schemas aligned with ds_tb.tool_names."""
    tb_dir = data_dir / "taskbench"
    doms = (
        ["data_dailylifeapis", "data_huggingface", "data_multimedia"]
        if domain == "pooled"
        else [domain if domain.startswith("data_") else f"data_{domain}"]
    )
    schema_by_canon: Dict[str, Dict[str, Any]] = {}
    for dom in doms:
        dom_short = dom.replace("data_", "")
        td = json.loads((tb_dir / dom / "tool_desc.json").read_text())
        for node in td["nodes"]:
            tname = node["id"]
            canon = f"{dom_short}::{tname}" if len(doms) > 1 else tname
            props: Dict[str, Any] = {}
            req: List[str] = []
            for idx_p, p in enumerate(node.get("parameters", [])):
                if isinstance(p, dict):
                    pname = str(p.get("name", f"arg{idx_p}"))
                    ptype = str(p.get("type", "string")).lower()
                    json_t = "number" if ptype in ("int", "integer", "float", "number") else "string"
                    props[pname] = {
                        "type": json_t,
                        "description": str(p.get("desc", ""))[:180],
                    }
                    req.append(pname)
                else:
                    pname = f"arg{idx_p}"
                    props[pname] = {"type": "string", "description": str(p)}
            schema_by_canon[canon] = {
                "type": "function",
                "function": {
                    "name": sanitize_fn_name(canon),
                    "description": str(node.get("desc", ""))[:320],
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": req[:3],
                    },
                },
            }

    aligned = [schema_by_canon[tn] for tn in ds_tb.tool_names]
    fn_to_canon = {sanitize_fn_name(tn): tn for tn in ds_tb.tool_names}
    return aligned, fn_to_canon


def compile_toolhop_sandbox(
    functions_code: Sequence[str], allowed_names: Optional[set[str]] = None
) -> Dict[str, Callable[..., Any]]:
    """Compile query-specific ToolHop Python tool implementations into a sandbox dict."""
    ns: Dict[str, Any] = {"__builtins__": __builtins__}
    for code in functions_code:
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                exec(code, ns)
        except Exception:
            continue
    callables: Dict[str, Callable[..., Any]] = {}
    for k, val in ns.items():
        if callable(val) and not k.startswith("_"):
            san = sanitize_fn_name(k)
            if allowed_names is None or k in allowed_names or san in allowed_names:
                callables[k] = val
                callables[san] = val
    return callables


def parse_tool_calls(text: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Extract (tool_name, arguments_dict) pairs from Qwen2.5 `<tool_call>` or JSON blocks."""
    calls: List[Tuple[str, Dict[str, Any]]] = []
    matches = _TOOL_CALL_TAG_RE.findall(text)
    if not matches:
        matches = _JSON_FENCE_RE.findall(text)
    if not matches and text.strip().startswith("{") and '"name"' in text:
        matches = [text.strip()]
    for raw_json in matches:
        try:
            obj = json.loads(raw_json)
        except Exception:
            continue
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append((str(obj["name"]), args))
    return calls


def extract_final_answer(text: str) -> str:
    """Extract clean final answer string from model output."""
    cleaned = _TOOL_CALL_TAG_RE.sub("", text).strip()
    m = _FINAL_ANSWER_RE.search(cleaned)
    if m:
        ans = m.group(1).strip()
    else:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        ans = lines[-1] if lines else ""
    return ans.strip(" .\"'`")


def normalize_answer(ans: Any) -> str:
    s = str(ans).strip().lower()
    s = re.sub(r"^(?:the\s+answer\s+is|answer:|final\s+answer:)\s*", "", s)
    s = re.sub(r"[,`$'\"]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s


def answers_match(pred: str, gold: str) -> bool:
    np_str = normalize_answer(pred)
    ng_str = normalize_answer(gold)
    if not np_str or not ng_str:
        return False
    if np_str == ng_str:
        return True
    # Substring check when concise numeric or exact phrase matches gold cleanly
    if len(ng_str) >= 2 and re.search(rf"(?<![a-z0-9]){re.escape(ng_str)}(?![a-z0-9])", np_str):
        return True
    return False


@dataclass
class AgentRunResult:
    answer_text: str
    exact_match: bool
    called_tool_names: List[str]
    called_tool_indices: List[int]
    used_mask: np.ndarray
    escape_triggered: bool
    escape_count: int
    prompt_tokens: int
    completion_tokens: int
    total_latency_ms: float
    turns: int
    chain_recall: float
    chain_f1: float


class MLXChatBackend:
    """Thin wrapper around mlx_lm chat inference with prefix KV caching and exact token counting."""

    def __init__(self, model_id: str = "mlx-community/Qwen2.5-7B-Instruct-4bit") -> None:
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache

        self.model_id = model_id
        self.model, self.tokenizer = load(model_id)
        self._mx = mx
        self._stream_generate = stream_generate
        self._make_prompt_cache = make_prompt_cache
        self._can_trim_prompt_cache = can_trim_prompt_cache
        self._trim_prompt_cache = trim_prompt_cache
        self._cache = None
        self._cache_tokens: List[int] = []
        self.last_cached_prefix_tokens: int = 0
        self.last_uncached_prompt_tokens: int = 0

    def reset_cache(self) -> None:
        self._cache = None
        self._cache_tokens = []
        try:
            self._mx.clear_cache()
        except Exception:
            pass

    def count_tokens(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> int:
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools if tools else None, tokenize=False, add_generation_prompt=True
        )
        return len(self.tokenizer.encode(prompt))

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        max_tokens: int = 256,
    ) -> Tuple[str, int, int, float]:
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools if tools else None, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = self.tokenizer.encode(prompt)
        p_toks = len(prompt_ids)

        lcp = 0
        if (
            self._cache is not None
            and len(self._cache_tokens) > 64
            and self._can_trim_prompt_cache(self._cache)
            and len(self._cache) > 0
            and int(self._cache[0].offset) == len(self._cache_tokens)
        ):
            limit = min(len(self._cache_tokens), p_toks - 1)
            while lcp < limit and self._cache_tokens[lcp] == prompt_ids[lcp]:
                lcp += 1
            if lcp >= 64:
                to_trim = len(self._cache_tokens) - lcp
                if to_trim > 0:
                    self._trim_prompt_cache(self._cache, to_trim)
                if int(self._cache[0].offset) != lcp:
                    self._cache = self._make_prompt_cache(self.model)
                    self._cache_tokens = []
                    lcp = 0
            else:
                self._cache = self._make_prompt_cache(self.model)
                self._cache_tokens = []
                lcp = 0
        else:
            self._cache = self._make_prompt_cache(self.model)
            self._cache_tokens = []
            lcp = 0

        input_ids = prompt_ids[lcp:]
        self.last_cached_prefix_tokens = lcp
        self.last_uncached_prompt_tokens = len(input_ids)

        t0 = time.perf_counter()
        text_parts: List[str] = []
        gen_ids: List[int] = []
        for resp in self._stream_generate(
            self.model,
            self.tokenizer,
            prompt=input_ids,
            max_tokens=max_tokens,
            prompt_cache=self._cache,
            prefill_step_size=512,
        ):
            text_parts.append(resp.text)
            gen_ids.append(int(resp.token))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = "".join(text_parts)
        kv_offset = int(self._cache[0].offset) if self._cache else 0
        self._cache_tokens = (prompt_ids + gen_ids)[:kv_offset]
        c_toks = len(gen_ids) if gen_ids else len(self.tokenizer.encode(out))
        return out, p_toks, c_toks, dt_ms


def run_toolhop_episode(
    backend,
    question: str,
    gold_answer: str,
    needed_mask: np.ndarray,
    all_tool_names: Sequence[str],
    all_schemas: Sequence[Dict[str, Any]],
    functions_code: Sequence[str],
    exposed_mask: np.ndarray,
    escalate_mask: Optional[np.ndarray] = None,
    enable_escape_hatch: bool = False,
    max_turns: int = 6,
    max_tokens_per_turn: int = 220,
) -> AgentRunResult:
    """Execute one real multi-turn ToolHop episode with optional Mode-B escape hatch."""
    n_tools = len(all_tool_names)
    cur_mask = exposed_mask.copy()
    san_to_idx = {sanitize_fn_name(n): i for i, n in enumerate(all_tool_names)}

    def _build_tools(mask: np.ndarray, esc_avail: bool) -> List[Dict[str, Any]]:
        ts = [all_schemas[i] for i in np.flatnonzero(mask)]
        if esc_avail:
            ts.append(REQUEST_MORE_TOOLS_SCHEMA)
        return ts

    def _compile_for_mask(mask: np.ndarray) -> Dict[str, Callable[..., Any]]:
        allowed = {all_tool_names[i] for i in np.flatnonzero(mask)} | {
            sanitize_fn_name(all_tool_names[i]) for i in np.flatnonzero(mask)
        }
        return compile_toolhop_sandbox(functions_code, allowed_names=allowed)

    executors = _compile_for_mask(cur_mask)
    system_msg = (
        "You are a precise multi-step tool-using assistant. Call the provided tools via "
        "<tool_call>{\"name\": ..., \"arguments\": ...}</tool_call> whenever needed to get exact facts; "
        "tools return deterministic grounded results. Do NOT guess multi-hop entities from memory. "
        "When you have the final result, respond with 'FINAL ANSWER: <concise answer>'."
    )
    if enable_escape_hatch:
        system_msg += (
            " If none of the currently provided tools match a required sub-step, call "
            "`request_more_tools` first to fetch more tools from the registry."
        )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": question},
    ]

    called_names: List[str] = []
    called_indices: List[int] = []
    used_mask = np.zeros(n_tools, dtype=bool)
    escape_triggered = False
    escape_count = 0
    total_prompt_tokens = 0
    total_comp_tokens = 0
    total_latency = 0.0
    final_ans = ""
    turns = 0

    for turn in range(max_turns):
        turns += 1
        tools_now = _build_tools(cur_mask, esc_avail=(enable_escape_hatch and not escape_triggered))
        reply, p_tok, c_tok, dt_ms = backend.chat(messages, tools_now, max_tokens=max_tokens_per_turn)
        if hasattr(backend, "last_uncached_prompt_tokens"):
            total_prompt_tokens += int(backend.last_uncached_prompt_tokens)
        elif turn == 0:
            # Record first-turn prompt size plus any escalation turn prompt overhead honestly
            total_prompt_tokens = p_tok
        elif escape_triggered and turn == 1:
            total_prompt_tokens += p_tok
        total_comp_tokens += c_tok
        total_latency += dt_ms

        calls = parse_tool_calls(reply)
        if not calls:
            final_ans = extract_final_answer(reply)
            break

        messages.append({"role": "assistant", "content": reply})
        tool_outputs: List[str] = []
        for cname, cargs in calls:
            if cname == REQUEST_MORE_TOOLS_NAME and enable_escape_hatch:
                escape_triggered = True
                escape_count += 1
                if escalate_mask is not None:
                    cur_mask = cur_mask | escalate_mask
                else:
                    cur_mask = np.ones(n_tools, dtype=bool)
                executors = _compile_for_mask(cur_mask)
                tool_outputs.append(
                    f"[Tool Registry Expanded]: Exposed {int(np.sum(cur_mask))} tools. "
                    "Retry the missing step with the newly available tools."
                )
                continue

            if cname in san_to_idx:
                tid = san_to_idx[cname]
                if cur_mask[tid]:
                    used_mask[tid] = True
                    called_indices.append(tid)
                    called_names.append(all_tool_names[tid])
            fn = executors.get(cname)
            if fn is None:
                res_obj = {"error": f"Tool '{cname}' is not exposed or unavailable."}
            else:
                try:
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        res_obj = fn(**cargs)
                except Exception as exc:
                    res_obj = {"error": f"Execution error calling {cname}: {exc}"}
            tool_outputs.append(f"Tool '{cname}' returned: {json.dumps(res_obj, ensure_ascii=False)}")

        messages.append({"role": "user", "content": "\n".join(tool_outputs)})
    else:
        final_ans = extract_final_answer(messages[-1]["content"]) if messages else ""

    n_need = max(1, int(np.sum(needed_mask)))
    n_pred = len(set(called_indices))
    tp = int(np.sum(used_mask & needed_mask))
    rec = float(tp / n_need)
    prec = float(tp / max(1, n_pred))
    f1 = 0.0 if (prec + rec) == 0.0 else float(2.0 * prec * rec / (prec + rec))
    exact = answers_match(final_ans, gold_answer)

    return AgentRunResult(
        answer_text=final_ans,
        exact_match=exact,
        called_tool_names=called_names,
        called_tool_indices=called_indices,
        used_mask=used_mask,
        escape_triggered=escape_triggered,
        escape_count=escape_count,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_comp_tokens,
        total_latency_ms=total_latency,
        turns=turns,
        chain_recall=rec,
        chain_f1=f1,
    )


def run_taskbench_planning_episode(
    backend,
    instruction: str,
    needed_mask: np.ndarray,
    all_tool_names: Sequence[str],
    all_schemas: Sequence[Dict[str, Any]],
    exposed_mask: np.ndarray,
    escalate_mask: Optional[np.ndarray] = None,
    enable_escape_hatch: bool = False,
    max_tokens: int = 384,
) -> AgentRunResult:
    """Execute real LLM multi-tool call planning on TaskBench and score against gold chain."""
    n_tools = len(all_tool_names)
    cur_mask = exposed_mask.copy()
    san_to_idx = {sanitize_fn_name(n): i for i, n in enumerate(all_tool_names)}

    sys_prompt = (
        "You are an API orchestration agent. Emit ALL tool calls needed to solve the user's request, "
        "one per <tool_call>{\"name\": ..., \"arguments\": ...}</tool_call> block in execution order. "
    )
    if enable_escape_hatch:
        sys_prompt += (
            "If a required capability is missing from the available tools, emit ONLY "
            "<tool_call>{\"name\": \"request_more_tools\", \"arguments\": {\"needed_capability\": \"...\"}}</tool_call>."
        )
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": instruction},
    ]

    called_names: List[str] = []
    called_indices: List[int] = []
    used_mask = np.zeros(n_tools, dtype=bool)
    escape_triggered = False
    escape_count = 0
    total_prompt = 0
    total_comp = 0
    total_lat = 0.0
    turns = 0
    reply = ""

    max_turns = 2 if enable_escape_hatch else 1
    for turn in range(max_turns):
        turns += 1
        tools_now = [all_schemas[i] for i in np.flatnonzero(cur_mask)]
        if enable_escape_hatch and not escape_triggered:
            tools_now.append(REQUEST_MORE_TOOLS_SCHEMA)
        reply, p_tok, c_tok, dt_ms = backend.chat(messages, tools_now, max_tokens=max_tokens)
        total_prompt += int(getattr(backend, "last_uncached_prompt_tokens", p_tok))
        total_comp += c_tok
        total_lat += dt_ms

        calls = parse_tool_calls(reply)
        esc_called = any(c[0] == REQUEST_MORE_TOOLS_NAME for c in calls)
        if esc_called and enable_escape_hatch and not escape_triggered:
            escape_triggered = True
            escape_count += 1
            cur_mask = cur_mask | (escalate_mask if escalate_mask is not None else np.ones(n_tools, dtype=bool))
            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"[Tool Registry Expanded to {int(np.sum(cur_mask))} tools]: "
                        "Now emit ALL required <tool_call> blocks for the entire task in execution order."
                    ),
                }
            )
            continue

        for cname, _ in calls:
            if cname in san_to_idx and cur_mask[san_to_idx[cname]]:
                tid = san_to_idx[cname]
                used_mask[tid] = True
                called_indices.append(tid)
                called_names.append(all_tool_names[tid])
        break

    n_need = max(1, int(np.sum(needed_mask)))
    tp = int(np.sum(used_mask & needed_mask))
    rec = float(tp / n_need)
    prec = float(tp / max(1, len(set(called_indices))))
    f1 = 0.0 if (prec + rec) == 0.0 else float(2.0 * prec * rec / (prec + rec))
    all_covered = bool(np.all(used_mask[needed_mask]))

    return AgentRunResult(
        answer_text=reply,
        exact_match=all_covered,
        called_tool_names=called_names,
        called_tool_indices=called_indices,
        used_mask=used_mask,
        escape_triggered=escape_triggered,
        escape_count=escape_count,
        prompt_tokens=total_prompt,
        completion_tokens=total_comp,
        total_latency_ms=total_lat,
        turns=turns,
        chain_recall=rec,
        chain_f1=f1,
    )


def build_bfcl_schemas(
    ds_bfcl: BenchmarkDataset,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    """Build OpenAI schemas matching ds_bfcl.tool_names + per-query sequential user turns."""
    bfcl_dir = data_dir / "bfcl"
    func_dir = bfcl_dir / "multi_turn_func_doc"
    schemas_by_name: Dict[str, Dict[str, Any]] = {}
    for fp in sorted(func_dir.glob("*.json")):
        for line in fp.read_text().splitlines():
            if not line.strip():
                continue
            fn = json.loads(line)
            fname = fn["name"]
            if fname in schemas_by_name:
                continue
            raw_p = json.dumps(fn.get("parameters", {"type": "object", "properties": {}})).replace(
                '"type": "dict"', '"type": "object"'
            )
            params = json.loads(raw_p)
            schemas_by_name[fname] = {
                "type": "function",
                "function": {
                    "name": sanitize_fn_name(fname),
                    "description": str(fn.get("description", ""))[:240],
                    "parameters": params,
                },
            }

    aligned = [schemas_by_name[n] for n in ds_bfcl.tool_names]
    per_query_turns: Dict[str, List[str]] = {}
    for split in ("base", "long_context", "miss_param"):
        q_path = bfcl_dir / f"BFCL_v4_multi_turn_{split}.json"
        for line in q_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            turns: List[str] = []
            for turn in row.get("question", []):
                ut = " ".join(
                    m.get("content", "") for m in turn if isinstance(m, dict) and m.get("role") == "user"
                ).strip()
                if ut:
                    turns.append(ut)
            if turns:
                per_query_turns[row["id"]] = turns
    return aligned, per_query_turns


def run_bfcl_multiturn_episode(
    backend,
    user_turns: Sequence[str],
    needed_mask: np.ndarray,
    all_tool_names: Sequence[str],
    all_schemas: Sequence[Dict[str, Any]],
    exposed_mask: np.ndarray,
    escalate_mask: Optional[np.ndarray] = None,
    enable_escape_hatch: bool = False,
    max_tokens_per_turn: int = 220,
) -> AgentRunResult:
    """Execute sequential multi-turn BFCL conversation with optional Mode-B escape hatch."""
    n_tools = len(all_tool_names)
    cur_mask = exposed_mask.copy()
    san_to_idx = {sanitize_fn_name(n): i for i, n in enumerate(all_tool_names)}

    sys_prompt = (
        "You are a multi-turn API execution assistant. On each user turn, emit the required tool calls "
        "in execution order using <tool_call>{\"name\": ..., \"arguments\": ...}</tool_call> blocks."
    )
    if enable_escape_hatch:
        sys_prompt += (
            " If a required capability for a turn is missing from the exposed tools, call "
            "`request_more_tools` first to expand the tool registry."
        )
    messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

    called_names: List[str] = []
    called_indices: List[int] = []
    used_mask = np.zeros(n_tools, dtype=bool)
    escape_triggered = False
    escape_count = 0
    total_prompt = 0
    total_comp = 0
    total_lat = 0.0
    total_turns = 0
    last_reply = ""

    for u_txt in user_turns:
        messages.append({"role": "user", "content": u_txt})
        # Allow at most 1 escalation retry per user turn
        for _ in range(2 if enable_escape_hatch and not escape_triggered else 1):
            total_turns += 1
            tools_now = [all_schemas[i] for i in np.flatnonzero(cur_mask)]
            if enable_escape_hatch and not escape_triggered:
                tools_now.append(REQUEST_MORE_TOOLS_SCHEMA)
            reply, p_tok, c_tok, dt_ms = backend.chat(messages, tools_now, max_tokens=max_tokens_per_turn)
            last_reply = reply
            total_prompt += int(getattr(backend, "last_uncached_prompt_tokens", p_tok))
            total_comp += c_tok
            total_lat += dt_ms

            calls = parse_tool_calls(reply)
            esc_called = any(c[0] == REQUEST_MORE_TOOLS_NAME for c in calls)
            if esc_called and enable_escape_hatch and not escape_triggered:
                escape_triggered = True
                escape_count += 1
                cur_mask = cur_mask | (escalate_mask if escalate_mask is not None else np.ones(n_tools, dtype=bool))
                messages.append({"role": "assistant", "content": reply})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"[Tool Registry Expanded to {int(np.sum(cur_mask))} tools]: "
                            "Now emit the <tool_call> blocks needed for the current request."
                        ),
                    }
                )
                continue

            step_ok = []
            for cname, _ in calls:
                if cname in san_to_idx and cur_mask[san_to_idx[cname]]:
                    tid = san_to_idx[cname]
                    used_mask[tid] = True
                    called_indices.append(tid)
                    called_names.append(all_tool_names[tid])
                    step_ok.append(f"{cname}: ok")
                elif cname != REQUEST_MORE_TOOLS_NAME:
                    step_ok.append(f"{cname}: error tool unavailable")
            messages.append({"role": "assistant", "content": reply})
            if step_ok:
                messages.append({"role": "user", "content": "Execution results: " + "; ".join(step_ok)})
            break

    n_need = max(1, int(np.sum(needed_mask)))
    tp = int(np.sum(used_mask & needed_mask))
    rec = float(tp / n_need)
    prec = float(tp / max(1, len(set(called_indices))))
    f1 = 0.0 if (prec + rec) == 0.0 else float(2.0 * prec * rec / (prec + rec))
    all_covered = bool(np.all(used_mask[needed_mask]))

    return AgentRunResult(
        answer_text=last_reply,
        exact_match=all_covered,
        called_tool_names=called_names,
        called_tool_indices=called_indices,
        used_mask=used_mask,
        escape_triggered=escape_triggered,
        escape_count=escape_count,
        prompt_tokens=total_prompt,
        completion_tokens=total_comp,
        total_latency_ms=total_lat,
        turns=total_turns,
        chain_recall=rec,
        chain_f1=f1,
    )
