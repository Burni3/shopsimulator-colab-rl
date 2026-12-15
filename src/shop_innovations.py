"""Custom RL & Privileged-Context OPSD (On-Policy Self-Distillation) plugins for ShopSimulator.

Kept strictly outside the upstream `pi-slime-shopsimulator` repository and loaded via PYTHONPATH.
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import defaultdict
from typing import Any

import aiohttp
import torch

from examples.ShopSimulator import generate as base_gen
from examples.ShopSimulator.common import SUB_SCORES
from slime.utils.types import Sample

logger = logging.getLogger(__name__)
_OPSD_SEM = None


def _get_opsd_sem():
    import asyncio
    global _OPSD_SEM
    if _OPSD_SEM is None:
        _OPSD_SEM = asyncio.Semaphore(int(os.environ.get("OPSD_CONCURRENCY", "1")))
    return _OPSD_SEM


def _compute_composite_reward(sample: Sample) -> float:
    """Blend r_loose with r_hard and strict-success bonus to close the loose-vs-hard gap."""
    mode = os.environ.get("SHOP_REWARD_MODE", "loose").strip().lower()
    meta = sample.metadata if isinstance(sample.metadata, dict) else {}
    r_loose = float(sample.reward or 0.0)
    if mode not in {"composite", "targeted_hard"}:
        return r_loose
    if not meta.get("env_done"):
        return -0.30 if mode == "targeted_hard" else 0.0
    if mode == "targeted_hard" and r_loose <= 1e-12:
        return -0.25
    detail = meta.get("reward_detail") or {}
    if not detail:
        return r_loose
    values = {
        name: float(detail.get(name, 1.0 if name == "r_option" else 0.0))
        for name in SUB_SCORES
    }
    r_hard = 1.0
    for v in values.values():
        r_hard *= v
    r_success = 1.0 if all(v == 1.0 for v in values.values()) else 0.0
    if mode == "targeted_hard":
        return 0.30 * r_loose + 0.45 * r_hard + 0.35 * r_success
    return 0.5 * r_loose + 0.5 * r_hard + 0.2 * r_success


def shaped_reward_post_process(args, samples: list[Sample]):
    """Group-normalized rewards with optional loose+hard composite shaping."""
    expected = int(args.n_samples_per_prompt)
    raw_rewards = [_compute_composite_reward(sample) for sample in samples]
    grouped: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for position, sample in enumerate(samples):
        if sample.group_index is None:
            raise RuntimeError("ShopSimulator sample is missing group_index")
        candidate_id = sample.rollout_id if sample.rollout_id is not None else sample.index
        if candidate_id is None:
            raise RuntimeError("ShopSimulator sample is missing candidate identity")
        grouped[int(sample.group_index)][int(candidate_id)].append(position)

    normalized = [0.0] * len(samples)
    use_std = bool(getattr(args, "grpo_std_normalization", True))
    nonzero_variance_groups = 0
    for group_index, candidates in grouped.items():
        if len(candidates) != expected:
            raise RuntimeError(
                f"ShopSimulator group {group_index} has {len(candidates)} candidates, expected {expected}"
            )
        group_positions = [pos for positions in candidates.values() for pos in positions]
        removed = [
            samples[pos].remove_sample or samples[pos].status == Sample.Status.ABORTED
            for pos in group_positions
        ]
        if any(removed):
            if not all(samples[pos].remove_sample for pos in group_positions):
                raise RuntimeError(f"ShopSimulator group {group_index} was only partially filtered")
            continue

        candidate_rewards = []
        for candidate_id, positions in candidates.items():
            values = [raw_rewards[pos] for pos in positions]
            if not all(math.isfinite(v) for v in values) or any(abs(v - values[0]) > 1e-6 for v in values[1:]):
                raise RuntimeError(f"inconsistent reward across candidate {candidate_id} fan-out fragments")
            candidate_rewards.append((candidate_id, values[0], positions))
        if max(v for _, v, _ in candidate_rewards) != min(v for _, v, _ in candidate_rewards):
            nonzero_variance_groups += 1
        mean = sum(v for _, v, _ in candidate_rewards) / expected
        centered = [v - mean for _, v, _ in candidate_rewards]
        if use_std:
            std = math.sqrt(sum(v * v for v in centered) / max(expected - 1, 1))
            centered = [v / (std + 1e-6) for v in centered]
        for (_, _, positions), adv in zip(candidate_rewards, centered, strict=True):
            for pos in positions:
                normalized[pos] = adv

    require_signal = os.environ.get("SHOP_REQUIRE_NONZERO_VARIANCE_PER_ROLLOUT", "0") not in {"0", "false", "False"}
    if require_signal and not getattr(args, "debug_rollout_only", False) and nonzero_variance_groups == 0:
        raise RuntimeError("zero-signal ShopSimulator rollout: no complete candidate group has reward variance")
    return raw_rewards, normalized


def _build_privileged_hint(meta: dict[str, Any]) -> str:
    """Build concise privileged outcome-grounded diagnostic context for OPSD self-teacher."""
    done = bool(meta.get("env_done"))
    detail = meta.get("reward_detail") or {}
    if not done or not detail:
        reason = meta.get("termination_reason") or "未完成下单"
        return (
            f"[事后特权诊断] 当前轨迹未能成功完成下单（终止原因：{reason}）。"
            "请以高标准审查每一步工具调用：优先精准搜索、核对全部商品属性/规格选项/价格上限后及时完成购买，"
            "避免无效重复操作或过早放弃。\n"
        )
    r_type = float(detail.get("r_type", 0.0))
    r_att = float(detail.get("r_att", 0.0))
    r_option = float(detail.get("r_option", 1.0))
    r_price = float(detail.get("r_price", 0.0))
    right_prod = meta.get("purchase_asin") is not None and meta.get("purchase_asin") == meta.get("goal_asin")
    issues = []
    if r_type < 1.0:
        issues.append("商品品类不匹配(r_type<1)")
    if r_att < 1.0:
        issues.append(f"商品属性未完全满足(r_att={r_att:.2f})")
    if r_option < 1.0:
        issues.append("规格/颜色/尺码选项选错(r_option<1)")
    if r_price < 1.0:
        issues.append("价格超出预算上限(r_price<1)")
    if not issues:
        return (
            "[事后特权诊断] 本次购物决策完全正确（品类、属性、规格选项、价格约束全部 1.0 达标"
            + ("且精准命中目标商品" if right_prod else "")
            + "）。请确认并强化此类规范高效的检索、核验与下单决策。\n"
        )
    issue_text = "；".join(issues)
    return (
        f"[事后特权诊断] 本次购买存在以下硬约束失分：{issue_text}。"
        "请严格按照目标要求审查每一步搜索词、商品筛选、规格选项点选和价格核验，"
        "对导致约束违背的草率或错误决策给予低置信度。\n"
    )


def _zero_teacher_logprobs(sample: Sample) -> torch.Tensor:
    resp_len = max(int(sample.response_length or 0), 1)
    if sample.rollout_log_probs is not None and len(sample.rollout_log_probs) == resp_len:
        return torch.tensor(sample.rollout_log_probs, dtype=torch.float32)
    return torch.zeros(resp_len, dtype=torch.float32)


async def _fetch_self_teacher_logprobs(
    sglang_url: str,
    input_ids: list[int],
    response_length: int,
    temperature: float,
) -> torch.Tensor | None:
    """Query the live colocate SGLang engine (prefill-only) for privileged self-teacher logprobs."""
    if response_length <= 0 or len(input_ids) <= response_length:
        return None
    start_len = max(0, len(input_ids) - response_length - 1)
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "temperature": temperature,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": start_len,
    }
    timeout = aiohttp.ClientTimeout(total=60)
    async with _get_opsd_sem():
        async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as client:
            async with client.post(f"{sglang_url}/generate", json=payload) as resp:
                if resp.status >= 400:
                    text = await resp.text()
                    logger.warning("OPSD self-teacher request failed (%s): %s", resp.status, text[:200])
                    return None
                data = await resp.json(content_type=None)
    meta_info = data.get("meta_info") if isinstance(data, dict) else None
    raw_lp = meta_info.get("input_token_logprobs") if isinstance(meta_info, dict) else None
    if not raw_lp:
        return None
    # SGLang returns (logprob, token_id, ...) starting at start_len; the first token at index 0 has None logprob.
    vals = [float(item[0]) for item in raw_lp if item and item[0] is not None]
    if len(vals) < response_length:
        return None
    tensor = torch.tensor(vals[-response_length:], dtype=torch.float32)
    if not torch.all(torch.isfinite(tensor)):
        return None
    return tensor


async def generate_opd_external(args, base_sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False):
    """Run Pi+ShopSimulator rollout, then query a larger external SGLang teacher (e.g. Qwen3.5-4B) for OPD logprobs."""
    samples = await base_gen.generate(args, base_sample, sampling_params, evaluation=evaluation)
    if evaluation or not getattr(args, "use_opd", False):
        return samples

    teacher_url = os.environ.get("OPD_TEACHER_URL", "http://127.0.0.1:13141")
    temperature = float(getattr(args, "rollout_temperature", 1.0) or 1.0)
    for sample in samples:
        if sample.remove_sample or sample.status == Sample.Status.ABORTED or not sample.tokens:
            sample.teacher_log_probs = _zero_teacher_logprobs(sample)
            continue
        resp_len = int(sample.response_length or 0)
        if resp_len <= 0 or len(sample.tokens) <= resp_len:
            sample.teacher_log_probs = _zero_teacher_logprobs(sample)
            continue
        try:
            t_lp = await _fetch_self_teacher_logprobs(
                sglang_url=teacher_url,
                input_ids=list(sample.tokens),
                response_length=resp_len,
                temperature=temperature,
            )
        except Exception as exc:
            logger.warning("External OPD teacher exception: %s", exc)
            t_lp = None
        meta = sample.metadata if isinstance(sample.metadata, dict) else {}
        if t_lp is not None:
            sample.teacher_log_probs = t_lp
            meta["opd_external_applied"] = True
        else:
            sample.teacher_log_probs = _zero_teacher_logprobs(sample)
            meta["opd_external_applied"] = False
        sample.metadata = meta
    return samples


async def generate_opsd(args, base_sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False):
    """Run real Pi+ShopSimulator rollout, then compute Privileged-Context OPSD teacher_log_probs."""
    samples = await base_gen.generate(args, base_sample, sampling_params, evaluation=evaluation)
    if evaluation or not getattr(args, "use_opd", False):
        return samples

    state = base_gen.AdapterService(args)
    tokenizer = state.adapter.tokenizer
    sglang_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
    max_ctx = int(getattr(args, "rollout_max_context_len", 16384) or 16384)
    temperature = float(getattr(args, "rollout_temperature", 1.0) or 1.0)

    for sample in samples:
        if sample.remove_sample or sample.status == Sample.Status.ABORTED or not sample.tokens:
            sample.teacher_log_probs = _zero_teacher_logprobs(sample)
            continue

        resp_len = int(sample.response_length or 0)
        if resp_len <= 0 or len(sample.tokens) <= resp_len:
            sample.teacher_log_probs = _zero_teacher_logprobs(sample)
            continue

        meta = sample.metadata if isinstance(sample.metadata, dict) else {}
        hint_text = "\n" + _build_privileged_hint(meta)
        hint_ids = tokenizer.encode(hint_text, add_special_tokens=False)

        prompt_ids = list(sample.tokens[:-resp_len])
        response_ids = list(sample.tokens[-resp_len:])

        # Inject privileged diagnostic cleanly at the end of the system message (before first <|im_end|>),
        # preserving valid Qwen3.5 chat template structure.
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id in prompt_ids:
            insert_pos = prompt_ids.index(im_end_id)
            priv_prompt_ids = prompt_ids[:insert_pos] + hint_ids + prompt_ids[insert_pos:]
        else:
            priv_prompt_ids = hint_ids + prompt_ids

        if len(priv_prompt_ids) + len(response_ids) <= max_ctx:
            priv_input_ids = priv_prompt_ids + response_ids
            try:
                t_lp = await _fetch_self_teacher_logprobs(
                    sglang_url=sglang_url,
                    input_ids=priv_input_ids,
                    response_length=resp_len,
                    temperature=temperature,
                )
            except Exception as exc:
                logger.warning("OPSD self-teacher exception: %s", exc)
                t_lp = None
        else:
            t_lp = None

        if t_lp is not None:
            sample.teacher_log_probs = t_lp
            meta["opsd_privileged_applied"] = True
        else:
            sample.teacher_log_probs = _zero_teacher_logprobs(sample)
            meta["opsd_privileged_applied"] = False
        sample.metadata = meta

    return samples


# ==============================================================================
# Phase-Decomposed + GiGPO Turn-Level Credit Assignment (Zero-Critic, Zero-VRAM)
# ==============================================================================
_CREDIT_TOKENIZER_CACHE: dict[str, Any] = {}
_ACTION_PARAM_RE = re.compile(r"<parameter=action>\s*(.*?)\s*</parameter>", re.DOTALL)
_ACTION_INLINE_RE = re.compile(r"(search\[[^\]]*\]|click\[[^\]]*\])", re.IGNORECASE)


def _get_credit_tokenizer(args):
    ckpt = getattr(args, "hf_checkpoint", None)
    if not ckpt:
        return None
    if ckpt not in _CREDIT_TOKENIZER_CACHE:
        from slime.utils.processing_utils import load_tokenizer
        _CREDIT_TOKENIZER_CACHE[ckpt] = load_tokenizer(ckpt, trust_remote_code=True)
    return _CREDIT_TOKENIZER_CACHE[ckpt]


def _classify_turn_phase(turn_text: str) -> str:
    """Classify one decoded assistant turn into Phase-1 (retrieval/product) vs Phase-2 (option/checkout)."""
    if "<function=shop_reset>" in turn_text or "shop_reset" in turn_text:
        return "phase1"
    m = _ACTION_PARAM_RE.search(turn_text)
    action = m.group(1).strip() if m else ""
    if not action:
        m2 = _ACTION_INLINE_RE.search(turn_text)
        action = m2.group(1).strip() if m2 else ""
    if not action:
        return "episode"
    low = action.lower()
    if low.startswith("search["):
        return "phase1"
    if low.startswith("click[") and low.endswith("]"):
        btn = action[6:-1].strip()
        bl = btn.lower()
        if bl in {"back to search", "< prev", "next >"}:
            return "phase1"
        if btn.isdigit() and len(btn) >= 8:
            return "phase1"
        # Option buttons, description/features/reviews, and buy now all belong to Phase-2 (product page)
        return "phase2"
    return "episode"


def _compute_phase_rewards(sample: Sample) -> tuple[float, float, float]:
    """Return (r_ep, r_prod, r_opt) verifiable sub-rewards for one ShopSimulator candidate."""
    meta = sample.metadata if isinstance(sample.metadata, dict) else {}
    r_loose = float(sample.reward or 0.0)
    if not meta.get("env_done"):
        return -0.30, -0.30, -0.30
    if r_loose <= 1e-12:
        return -0.25, -0.25, -0.25
    detail = meta.get("reward_detail") or {}
    if not detail:
        return r_loose, r_loose, r_loose
    values = {
        name: float(detail.get(name, 1.0 if name == "r_option" else 0.0))
        for name in SUB_SCORES
    }
    r_type = values["r_type"]
    r_att = values["r_att"]
    r_opt_raw = values["r_option"]
    r_price = values["r_price"]
    r_hard = r_type * r_att * r_opt_raw * r_price
    r_success = 1.0 if all(v == 1.0 for v in values.values()) else 0.0
    same_asin = (
        1.0
        if (meta.get("purchase_asin") and meta.get("goal_asin") and str(meta["purchase_asin"]) == str(meta["goal_asin"]))
        else 0.0
    )
    r_ep = 0.30 * r_loose + 0.45 * r_hard + 0.35 * r_success
    # Phase-1 reward isolates search & product selection (independent of r_option!)
    r_prod = 0.50 * (r_type * r_att * r_price) + 0.50 * same_asin
    # Phase-2 reward isolates product-page SKU option selection & strict checkout
    r_opt = 0.50 * r_opt_raw + 0.50 * r_success
    return r_ep, r_prod, r_opt


def _center_values(vals: list[float], use_std: bool) -> list[float]:
    if not vals:
        return []
    mean = sum(vals) / len(vals)
    centered = [v - mean for v in vals]
    if use_std and len(vals) > 1:
        std = math.sqrt(sum(v * v for v in centered) / max(len(vals) - 1, 1))
        centered = [v / (std + 1e-6) for v in centered]
    return centered


def _build_per_token_turn_advantages(
    sample: Sample,
    tokenizer: Any,
    a_ep: float,
    a_prod: float,
    a_opt: float,
    phase_blend: float = 0.70,
) -> tuple[list[float], dict[str, int]]:
    resp_len = int(sample.response_length or 0)
    if resp_len <= 0:
        return [], {"phase1": 0, "phase2": 0, "episode": 0}
    loss_mask = sample.loss_mask if sample.loss_mask is not None else [1] * resp_len
    if sample.remove_sample or sample.status == Sample.Status.ABORTED or not sample.tokens:
        return [0.0] * resp_len, {"phase1": 0, "phase2": 0, "episode": 0}

    resp_tokens = list(sample.tokens[-resp_len:])
    adv_vec = [0.0] * resp_len
    counts = {"phase1": 0, "phase2": 0, "episode": 0}

    a_p1 = phase_blend * a_prod + (1.0 - phase_blend) * a_ep
    a_p2 = phase_blend * a_opt + (1.0 - phase_blend) * a_ep

    # Find each contiguous loss_mask == 1 span (one assistant turn)
    t = 0
    while t < resp_len:
        if loss_mask[t] <= 0:
            t += 1
            continue
        start = t
        while t < resp_len and loss_mask[t] > 0:
            t += 1
        end = t
        if tokenizer is not None:
            turn_text = tokenizer.decode(resp_tokens[start:end], skip_special_tokens=False)
            phase = _classify_turn_phase(turn_text)
        else:
            phase = "episode"
        counts[phase] += 1
        val = a_p1 if phase == "phase1" else (a_p2 if phase == "phase2" else a_ep)
        for pos in range(start, end):
            adv_vec[pos] = float(val)
    return adv_vec, counts


def credit_assignment_reward_post_process(args, samples: list[Sample]):
    """Phase-Decomposed + GiGPO Turn-Level Credit Assignment for multi-turn ShopSimulator.

    Computes per-turn token advantages (Phase-1 retrieval vs Phase-2 GiGPO same-ASIN option/checkout)
    and transports them cleanly to Megatron via `sample.teacher_log_probs` (with `--use-opd` disabled).
    """
    expected = int(args.n_samples_per_prompt)
    use_std = os.environ.get("SHOP_CREDIT_USE_STD", "0") not in {"0", "false", "False"}
    phase_blend = float(os.environ.get("SHOP_CREDIT_PHASE_BLEND", "0.70"))
    tokenizer = _get_credit_tokenizer(args)

    triples = [_compute_phase_rewards(s) for s in samples]
    raw_ep_rewards = [t[0] for t in triples]

    grouped: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for position, sample in enumerate(samples):
        if sample.group_index is None:
            raise RuntimeError("ShopSimulator sample is missing group_index")
        candidate_id = sample.rollout_id if sample.rollout_id is not None else sample.index
        if candidate_id is None:
            raise RuntimeError("ShopSimulator sample is missing candidate identity")
        grouped[int(sample.group_index)][int(candidate_id)].append(position)

    ep_advantages = [0.0] * len(samples)
    nonzero_variance_groups = 0
    gigpo_active_subgroups = 0
    total_counts = {"phase1": 0, "phase2": 0, "episode": 0}

    for group_index, candidates in grouped.items():
        if len(candidates) != expected:
            raise RuntimeError(
                f"ShopSimulator group {group_index} has {len(candidates)} candidates, expected {expected}"
            )
        group_positions = [pos for positions in candidates.values() for pos in positions]
        removed = [
            samples[pos].remove_sample or samples[pos].status == Sample.Status.ABORTED
            for pos in group_positions
        ]
        if any(removed):
            if not all(samples[pos].remove_sample for pos in group_positions):
                raise RuntimeError(f"ShopSimulator group {group_index} was only partially filtered")
            for pos in group_positions:
                samples[pos].teacher_log_probs = _zero_teacher_logprobs(samples[pos])
            continue

        cand_list = []
        for candidate_id, positions in candidates.items():
            ep0, prod0, opt0 = triples[positions[0]]
            meta0 = samples[positions[0]].metadata if isinstance(samples[positions[0]].metadata, dict) else {}
            asin = str(meta0.get("purchase_asin") or "") if meta0.get("env_done") else ""
            cand_list.append((candidate_id, ep0, prod0, opt0, asin, positions))

        ep_vals = [c[1] for c in cand_list]
        prod_vals = [c[2] for c in cand_list]
        opt_vals = [c[3] for c in cand_list]
        if max(ep_vals) != min(ep_vals) or max(prod_vals) != min(prod_vals) or max(opt_vals) != min(opt_vals):
            nonzero_variance_groups += 1

        a_ep_list = _center_values(ep_vals, use_std=use_std)
        a_prod_list = _center_values(prod_vals, use_std=use_std)
        a_opt_global = _center_values(opt_vals, use_std=use_std)

        # GiGPO same-ASIN local sub-group advantage for Phase-2 (option/checkout turns)
        asin_buckets: dict[str, list[int]] = defaultdict(list)
        for idx_c, c in enumerate(cand_list):
            if c[4]:
                asin_buckets[c[4]].append(idx_c)

        a_opt_list = list(a_opt_global)
        for asin, idxs in asin_buckets.items():
            if len(idxs) >= 2:
                sub_opts = [opt_vals[k] for k in idxs]
                if max(sub_opts) > min(sub_opts) + 1e-9:
                    gigpo_active_subgroups += 1
                    sub_advs = _center_values(sub_opts, use_std=False)
                    for k, adv_val in zip(idxs, sub_advs, strict=True):
                        a_opt_list[k] = adv_val

        for idx_c, c in enumerate(cand_list):
            _, _, _, _, _, positions = c
            a_ep_c = a_ep_list[idx_c]
            a_prod_c = a_prod_list[idx_c]
            a_opt_c = a_opt_list[idx_c]
            for pos in positions:
                ep_advantages[pos] = a_ep_c
                adv_vec, cnts = _build_per_token_turn_advantages(
                    samples[pos],
                    tokenizer,
                    a_ep=a_ep_c,
                    a_prod=a_prod_c,
                    a_opt=a_opt_c,
                    phase_blend=phase_blend,
                )
                samples[pos].teacher_log_probs = adv_vec
                for k, v in cnts.items():
                    total_counts[k] += v

    logger.info(
        "[CreditAssign] groups=%d nonzero_var=%d gigpo_subgroups=%d turns(p1=%d, p2=%d, ep=%d) use_std=%s",
        len(grouped),
        nonzero_variance_groups,
        gigpo_active_subgroups,
        total_counts["phase1"],
        total_counts["phase2"],
        total_counts["episode"],
        use_std,
    )
    require_signal = os.environ.get("SHOP_REQUIRE_NONZERO_VARIANCE_PER_ROLLOUT", "0") not in {"0", "false", "False"}
    if require_signal and not getattr(args, "debug_rollout_only", False) and nonzero_variance_groups == 0:
        raise RuntimeError("zero-signal ShopSimulator rollout: no complete candidate group has reward variance")
    return raw_ep_rewards, ep_advantages


def credit_assignment_advantage_fn(args, rollout_data: dict[str, Any]) -> None:
    """Megatron custom advantage hook: load per-turn advantages transported in rollout_data['teacher_log_probs']."""
    kl = rollout_data["kl"]
    per_tok = rollout_data.get("teacher_log_probs")
    if per_tok is None or len(per_tok) != len(kl):
        # Safe fallback to scalar episode rewards if teacher_log_probs was not populated
        rewards = torch.tensor(rollout_data["rewards"], dtype=torch.float32, device=kl[0].device)
        returns = [torch.ones_like(kl[i]) * rewards[i] for i in range(len(kl))]
        rollout_data["advantages"] = [r.clone() for r in returns]
        rollout_data["returns"] = returns
        return

    advantages = []
    returns = []
    for i in range(len(kl)):
        t = per_tok[i].to(device=kl[i].device, dtype=torch.float32)
        if t.shape != kl[i].shape:
            raise RuntimeError(
                f"CreditAssign shape mismatch at sample {i}: per_tok={tuple(t.shape)} vs kl={tuple(kl[i].shape)}"
            )
        advantages.append(t)
        returns.append(t.clone())
    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns
