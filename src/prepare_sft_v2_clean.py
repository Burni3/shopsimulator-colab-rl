#!/usr/bin/env python3
"""V2 Surgical SFT Data Curation for ShopSimulator (49K Vocab).

Three targeted fixes for V1 SFT bad cases:
1. Trajectory-level strict gate: r_hard == 1.0 (reward == 1.0 & done == True & context_trace_valid),
   eliminating the 125 imperfect teacher trajectories (74 skipped/wrong-option + 51 wrong-product).
2. Turn-level action validity sanitizer: removes individual illegal teacher turns even inside
   reward==1.0 trajectories (early_buy_now, malformed_dsl, click_not_in_available_buttons,
   search_when_disabled, non-single tool calls).
3. Targeted curriculum upsampling (2x): upsamples SKU option-selection turns (click_option) and
   error-recovery / backtracking turns (back to search, < prev, next >, post-backtrack search)
   plus multi-option trajectories to counteract the 56% one-shot premature-purchase bias.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from slime.utils.mask_utils import MultiTurnLossMaskGenerator
from slime.utils.processing_utils import load_tokenizer

TOOLS = [
    {"type": "function", "function": {"name": "shop_reset", "description": "Start the assigned shopping task.", "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {"name": "shop_act", "description": "Send one native ShopSimulator action.", "parameters": {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"], "additionalProperties": False}}},
]


def text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict) and part.get("type") == "text")


def to_qwen_message(message: dict, *, trainable: bool) -> dict:
    role = message["role"]
    if role in {"system", "user"}:
        return {"role": role, "content": text_content(message.get("content")), "step_loss_mask": 0}
    if role == "toolResult":
        return {"role": "tool", "content": text_content(message.get("content")), "tool_call_id": str(message.get("toolCallId", "")), "step_loss_mask": 0}
    if role != "assistant":
        raise ValueError(f"unsupported pi role: {role}")
    parts = message.get("content") or []
    if any(isinstance(part, dict) and part.get("type") == "thinking" for part in parts):
        raise ValueError("thinking block reached SFT conversion")
    result: dict[str, Any] = {"role": "assistant", "content": text_content(parts), "step_loss_mask": 1 if trainable else 0}
    calls = []
    for part in parts if isinstance(parts, list) else []:
        if isinstance(part, dict) and part.get("type") == "toolCall":
            calls.append({"id": str(part.get("id", "")), "type": "function", "function": {"name": part["name"], "arguments": part.get("arguments") or {}}})
    if calls:
        result["tool_calls"] = calls
    return result


def percentile(values: list[int], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))])


def _prev_tool_obs(messages: list[dict], target_index: int) -> str:
    for idx in range(target_index - 1, -1, -1):
        if messages[idx].get("role") == "toolResult":
            content = messages[idx].get("content") or []
            if isinstance(content, str):
                return content
            return "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
    return ""


def _classify_and_validate_turn(
    target: dict,
    prev_obs: str,
    turn_index: int,
    total_turns: int,
    saw_backtrack_earlier: bool,
) -> tuple[bool, str]:
    parts = target.get("content") or []
    tcs = [p for p in parts if isinstance(p, dict) and p.get("type") == "toolCall"]
    if len(tcs) != 1:
        return False, "not_single_toolcall"
    tc = tcs[0]
    name = tc.get("name")
    if name == "shop_reset":
        return True, "shop_reset"
    if name != "shop_act":
        return False, "illegal_tool"

    act = str((tc.get("arguments") or {}).get("action", "")).strip()
    if not ((act.startswith("search[") or act.startswith("click[")) and act.endswith("]")):
        return False, "malformed_dsl"
    if act.startswith("search[query=") or act.startswith('search["') or act.startswith("search['"):
        return False, "bad_search_syntax"

    if act.lower() == "click[buy now]" and turn_index < total_turns - 1:
        return False, "early_buy_now"

    if act.startswith("click["):
        btn = act[6:-1]
        m_btn = re.search(r"可点击的按钮:\s*(\[.*\])", prev_obs)
        if m_btn:
            try:
                avail = {str(x).lower() for x in json.loads(m_btn.group(1))}
                if btn.lower() not in avail:
                    return False, "click_not_in_available_buttons"
            except Exception:
                pass
        bl = btn.lower()
        if bl == "buy now":
            return True, "click_buy_now"
        if bl in {"back to search", "< prev", "next >"}:
            return True, "click_backtrack"
        if bl in {"description", "features", "reviews"}:
            return True, "click_inspect"
        if btn.isdigit() and len(btn) >= 8:
            return True, "click_product"
        return True, "click_option"

    # search[...]
    if "搜索功能是否可用: False" in prev_obs:
        return False, "search_when_disabled"
    return True, ("search_retry" if saw_backtrack_earlier else "search_first")


def prepare_v2(
    input_dir: Path,
    output_dir: Path,
    tokenizer_path: str,
    max_tokens: int,
    global_batch_size: int = 3,
    upsample_option_and_backtrack: bool = True,
) -> dict:
    raw_files = sorted((input_dir / "raw").rglob("*.json"))
    candidates = [json.loads(path.read_text(encoding="utf-8")) for path in raw_files]

    tokenizer = load_tokenizer(tokenizer_path, trust_remote_code=True)
    masker = MultiTurnLossMaskGenerator(tokenizer, tokenizer_type="qwen3_5")

    traj_stats = Counter()
    bad_turn_reasons = Counter()
    kept_turn_types = Counter()
    upsampled_turn_types = Counter()
    base_examples: list[dict[str, Any]] = []
    extra_examples: list[dict[str, Any]] = []

    for row in candidates:
        if not row.get("accepted"):
            traj_stats["not_accepted"] += 1
            continue
        if not row.get("done") or float(row.get("reward", 0.0) or 0.0) < 1.0 - 1e-9:
            traj_stats["imperfect_reward_filtered"] += 1
            continue
        traces = row.get("paired_context_traces") or []
        snapshots = row.get("context_snapshots") or []
        if not row.get("context_trace_valid") or len(traces) != len(snapshots):
            traj_stats["invalid_context_trace"] += 1
            continue

        traj_stats["pure_perfect_kept"] += 1
        messages = row["messages"]
        total_turns = len(traces)

        # Count clean option clicks in this trajectory to identify multi-option tasks
        opt_clicks_in_traj = 0
        for ti, snap in enumerate(snapshots):
            target = messages[int(snap["assistant_message_index"])]
            prev_obs = _prev_tool_obs(messages, int(snap["assistant_message_index"]))
            ok, kind = _classify_and_validate_turn(target, prev_obs, ti, total_turns, False)
            if ok and kind == "click_option":
                opt_clicks_in_traj += 1

        saw_backtrack = False
        for turn_index, trace in enumerate(traces):
            target_index = int(snapshots[turn_index]["assistant_message_index"])
            target = messages[target_index]
            prev_obs = _prev_tool_obs(messages, target_index)
            ok, kind = _classify_and_validate_turn(
                target, prev_obs, turn_index, total_turns, saw_backtrack
            )
            if not ok:
                bad_turn_reasons[kind] += 1
                continue
            if kind == "click_backtrack":
                saw_backtrack = True

            qwen_messages = [to_qwen_message(m, trainable=False) for m in trace["messages"]]
            qwen_messages.append(to_qwen_message(target, trainable=True))
            token_ids, loss_mask = masker.get_loss_mask(qwen_messages, tools=TOOLS)
            if len(token_ids) != len(loss_mask) or not any(loss_mask):
                bad_turn_reasons["invalid_loss_mask"] += 1
                continue
            if len(token_ids) > max_tokens:
                bad_turn_reasons["over_token_limit"] += 1
                continue

            example_id = f"{row['trajectory_id']}:turn-{turn_index}"
            item = {
                "messages": qwen_messages,
                "tools": TOOLS,
                "metadata": {
                    "example_id": example_id,
                    "trajectory_id": row["trajectory_id"],
                    "task_id": row["task_id"],
                    "assistant_turn_index": turn_index,
                    "turn_kind": kind,
                    "opt_clicks_in_traj": opt_clicks_in_traj,
                    "reward": row["reward"],
                    "token_count": len(token_ids),
                    "target_token_count": sum(loss_mask),
                },
            }
            base_examples.append(item)
            kept_turn_types[kind] += 1

            # Targeted 2x curriculum upsampling for high-leverage bad-case fixes
            if upsample_option_and_backtrack and (
                kind in {"click_option", "click_backtrack", "search_retry"}
                or (opt_clicks_in_traj >= 2 and kind == "click_buy_now")
            ):
                dup = json.loads(json.dumps(item, ensure_ascii=False))
                dup["metadata"]["example_id"] = f"{example_id}:upsample1"
                extra_examples.append(dup)
                upsampled_turn_types[kind] += 1

    all_examples = base_examples + extra_examples
    keep_n = (len(all_examples) // global_batch_size) * global_batch_size
    dropped_mod = len(all_examples) - keep_n
    final_examples = all_examples[:keep_n]

    output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / "turn_examples_v2_clean.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for row in final_examples:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")

    token_counts = [row["metadata"]["token_count"] for row in final_examples]
    target_counts = [row["metadata"]["target_token_count"] for row in final_examples]
    summary = {
        "schema_version": 2,
        "tokenizer": tokenizer_path,
        "max_tokens": max_tokens,
        "global_batch_size": global_batch_size,
        "upsample_option_and_backtrack": upsample_option_and_backtrack,
        "candidates": len(candidates),
        "traj_stats": dict(traj_stats),
        "bad_turns_filtered": sum(bad_turn_reasons.values()),
        "bad_turn_reasons": dict(bad_turn_reasons),
        "base_clean_turns": len(base_examples),
        "kept_turn_types": dict(kept_turn_types),
        "upsampled_turns": len(extra_examples),
        "upsampled_turn_types": dict(upsampled_turn_types),
        "dropped_for_gbs_divisibility": dropped_mod,
        "final_turn_examples": len(final_examples),
        "steps_per_epoch": len(final_examples) // global_batch_size,
        "token_count_mean": statistics.mean(token_counts) if token_counts else 0,
        "token_count_p95": percentile(token_counts, 0.95),
        "token_count_max": max(token_counts, default=0),
        "target_token_count_mean": statistics.mean(target_counts) if target_counts else 0,
    }
    (output_dir / "turn_examples_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--global-batch-size", type=int, default=3)
    ap.add_argument("--no-upsample", action="store_true")
    args = ap.parse_args()
    summary = prepare_v2(
        args.input_dir,
        args.output_dir,
        args.tokenizer,
        args.max_tokens,
        args.global_batch_size,
        upsample_option_and_backtrack=not args.no_upsample,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2), flush=True)


if __name__ == "__main__":
    main()
