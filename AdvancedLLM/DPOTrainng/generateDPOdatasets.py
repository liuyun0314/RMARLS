"""
Generate DPO preference pairs with RL-style sampling.

For each scheduling state, this script samples several local actions from the
current SFT policy, applies each action through the scheduling environment,
greedily completes the remaining schedule, and ranks candidates by a reward
based mainly on final feasibility and makespan.

Output JSONL format is compatible with common DPO trainers:
{"prompt": str, "chosen": str, "rejected": str, ...metadata}
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# CUDA_VISIBLE_DEVICES must be set before importing torch through the inference module.
def _extract_cli_value(flag_name: str) -> Optional[str]:
    for i, arg in enumerate(sys.argv):
        if arg == flag_name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith(flag_name + "="):
            return arg.split("=", 1)[1]
    return None


DEFAULT_CUDA_VISIBLE_DEVICES = "1,2"
DEFAULT_DEVICE_MAP_MODE = "auto"

_cli_cvd = _extract_cli_value("--cuda-visible-devices")
if _cli_cvd:
    os.environ["CUDA_VISIBLE_DEVICES"] = _cli_cvd
elif "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = DEFAULT_CUDA_VISIBLE_DEVICES


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from AdvancedLLM.SFTtraining.generateSFTdataset import (  # noqa: E402
    canonicalize_instance,
    format_scheduler_prompt,
)
from AdvancedLLM.SFTtraining.infer_full_schedule_with_sft import (  # noqa: E402
    RolloutState,
    ModelRunner,
    _dtype_from_str,
    _parse_response_schedule,
    all_done,
    apply_window_action,
    build_instance_index,
    check_schedule_feasibility,
    collect_instance_files,
    greedy_fill_in_window,
    load_instances_from_file,
    machine_release_from_state,
    makespan_of,
    next_window_start,
    ready_ops_from_state,
)


EPS = 1e-9
logger = logging.getLogger(__name__)


@dataclass
class InstanceContext:
    instance: Dict[str, Any]
    op_index: Dict[Tuple[int, int], Any]
    job_ops: Dict[int, List[int]]
    job_arrival: Dict[int, float]
    machine_names: List[str]


@dataclass
class Candidate:
    source: str
    text: str
    raw_text: str
    response_schedule: Dict[str, List[List[int]]]
    reward: float
    makespan: float
    final_valid: bool
    parse_ok: bool
    requested_ops: int
    action_added: int
    filtered_ops: int
    no_progress: bool
    violations: Dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate makespan-oriented DPO pairs by rule/random candidates and environment evaluation."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/yunliu/Code/5/AdvancedLLM/SFTtraining/output/scheduler_sft_swift_7b/v7-20260429-150907/checkpoint-6609",
        help="SFT model path. Only used when --num-model-samples > 0.",
    )
    parser.add_argument(
        "--instance-path",
        type=str,
        default="/home/yunliu/Code/5/dfjsp-llm/data_jsons/MK/",
        help="Instance json file or directory containing json/jsonl/ndjson files.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(CURRENT_DIR / "dpo_pairs_rl_makespan.jsonl"),
        help="Output DPO JSONL path.",
    )
    parser.add_argument("--max-instances", type=int, default=None)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--max-pairs-per-instance", type=int, default=None)
    parser.add_argument("--window-size", type=float, default=10.0)
    parser.add_argument("--max-windows", type=int, default=100000)
    parser.add_argument(
        "--num-model-samples",
        type=int,
        default=0,
        help="Number of SFT model-sampled candidates per prompt. Default 0 means no model is loaded.",
    )
    parser.add_argument("--num-random-candidates", type=int, default=4)
    parser.add_argument("--include-rule-candidates", action="store_true", default=True)
    parser.add_argument("--no-include-rule-candidates", dest="include_rule_candidates", action="store_false")
    parser.add_argument("--margin", type=float, default=0.01, help="Minimum reward gap for keeping a DPO pair.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--do-sample", action="store_true", default=True)
    parser.add_argument("--no-do-sample", dest="do_sample", action="store_false")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--torch-dtype",
        type=str,
        choices=["float16", "bfloat16", "float32"],
        default="float16",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        type=str,
        default=os.environ.get("CUDA_VISIBLE_DEVICES", DEFAULT_CUDA_VISIBLE_DEVICES),
    )
    parser.add_argument(
        "--device-map-mode",
        type=str,
        choices=["single", "auto"],
        default=DEFAULT_DEVICE_MAP_MODE,
    )
    parser.add_argument("--valid-bonus", type=float, default=1.0)
    parser.add_argument("--invalid-final-penalty", type=float, default=2.0)
    parser.add_argument("--invalid-json-penalty", type=float, default=0.5)
    parser.add_argument("--filtered-action-penalty", type=float, default=0.05)
    parser.add_argument("--no-progress-penalty", type=float, default=0.2)
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def clone_state(state: RolloutState) -> RolloutState:
    return RolloutState(
        machine_available=dict(state.machine_available),
        job_next_idx=dict(state.job_next_idx),
        job_ready_time=dict(state.job_ready_time),
    )


def initial_state(ctx: InstanceContext) -> RolloutState:
    return RolloutState(
        machine_available={m: 0.0 for m in ctx.machine_names},
        job_next_idx={jid: 0 for jid in ctx.job_ops.keys()},
        job_ready_time={jid: float(ctx.job_arrival[jid]) for jid in ctx.job_ops.keys()},
    )


def sorted_schedule(schedule: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        schedule,
        key=lambda x: (float(x["begin_time"]), str(x["assignedMachine"]), int(x["idJob"]), int(x["idOperation"])),
    )


def empty_response_schedule(machine_names: List[str]) -> Dict[str, List[List[int]]]:
    return {m: [] for m in machine_names}


def normalize_response_schedule(
    response_schedule: Dict[str, List[List[int]]],
    machine_names: List[str],
) -> Dict[str, List[List[int]]]:
    machine_set = set(machine_names)
    normalized = empty_response_schedule(machine_names)
    for machine_name, ops in response_schedule.items():
        if machine_name not in machine_set:
            continue
        cleaned: List[List[int]] = []
        seen = set()
        for pair in ops:
            if not isinstance(pair, list) or len(pair) < 2:
                continue
            key = (int(pair[0]), int(pair[1]))
            if key in seen:
                continue
            seen.add(key)
            cleaned.append([key[0], key[1]])
        normalized[machine_name] = cleaned
    return normalized


def response_schedule_to_text(
    response_schedule: Dict[str, List[List[int]]],
    machine_names: List[str],
) -> str:
    normalized = normalize_response_schedule(response_schedule, machine_names)
    return json.dumps({"schedule": normalized}, ensure_ascii=False, separators=(",", ":"))


def count_requested_ops(response_schedule: Dict[str, List[List[int]]]) -> int:
    return sum(len(ops) for ops in response_schedule.values() if isinstance(ops, list))


def response_from_added(
    machine_names: List[str],
    added: List[Dict[str, Any]],
) -> Dict[str, List[List[int]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {m: [] for m in machine_names}
    for op in added:
        machine_name = str(op["assignedMachine"])
        grouped.setdefault(machine_name, []).append(op)

    response_schedule = empty_response_schedule(machine_names)
    for machine_name in machine_names:
        ops = sorted(
            grouped.get(machine_name, []),
            key=lambda x: (float(x["begin_time"]), int(x["idJob"]), int(x["idOperation"])),
        )
        response_schedule[machine_name] = [[int(op["idJob"]), int(op["idOperation"])] for op in ops]
    return response_schedule


def complete_with_greedy(
    ctx: InstanceContext,
    state: RolloutState,
    prefix_schedule: List[Dict[str, Any]],
    current_time: float,
    max_steps: int,
) -> List[Dict[str, Any]]:
    schedule = copy.deepcopy(prefix_schedule)
    ws = float(current_time)

    for _ in range(max_steps):
        if all_done(state, ctx.job_ops):
            break

        ready_ops = ready_ops_from_state(state, ctx.op_index, ctx.job_ops, ctx.job_arrival, ws)
        if ready_ops:
            added = greedy_fill_in_window(
                state=state,
                ready_ops=ready_ops,
                already_assigned=[],
                op_index=ctx.op_index,
                machine_names=ctx.machine_names,
                ws=ws,
                we=float("inf"),
            )
            if added:
                schedule.extend(added)

        next_ws = next_window_start(ws, ws, state, ctx.job_ops, ctx.job_arrival)
        if next_ws <= ws + EPS:
            next_ws = min(
                [
                    t
                    for t in list(state.machine_available.values()) + list(state.job_ready_time.values())
                    if float(t) > ws + EPS
                ],
                default=ws + 1.0,
            )
        ws = float(next_ws)

    return sorted_schedule(schedule)


def build_context(instance: Dict[str, Any]) -> Optional[InstanceContext]:
    op_index, job_ops, job_arrival, machine_names = build_instance_index(instance)
    if not job_ops or not machine_names:
        return None
    return InstanceContext(
        instance=instance,
        op_index=op_index,
        job_ops=job_ops,
        job_arrival=job_arrival,
        machine_names=machine_names,
    )


def baseline_makespan_from_state(
    ctx: InstanceContext,
    state: RolloutState,
    prefix_schedule: List[Dict[str, Any]],
    ws: float,
    max_steps: int,
) -> float:
    schedule = complete_with_greedy(ctx, clone_state(state), prefix_schedule, ws, max_steps)
    valid, _ = check_schedule_feasibility(ctx.instance, schedule)
    if not valid:
        return float("inf")
    return makespan_of(schedule)


def evaluate_candidate(
    ctx: InstanceContext,
    base_state: RolloutState,
    prefix_schedule: List[Dict[str, Any]],
    ws: float,
    we: float,
    ready_ops: List[Dict[str, Any]],
    response_schedule: Dict[str, List[List[int]]],
    response_text: str,
    raw_text: str,
    source: str,
    parse_ok: bool,
    baseline_makespan: float,
    args: argparse.Namespace,
) -> Candidate:
    eval_state = clone_state(base_state)
    requested_ops = count_requested_ops(response_schedule)

    action_added, assigned_pairs = apply_window_action(
        state=eval_state,
        response_schedule=response_schedule,
        ready_ops=ready_ops,
        op_index=ctx.op_index,
        job_ops=ctx.job_ops,
        machine_names=ctx.machine_names,
        ws=ws,
        we=we,
    )

    filtered_ops = max(0, requested_ops - len(assigned_pairs))
    no_progress = len(ready_ops) > 0 and len(action_added) == 0
    eval_prefix = copy.deepcopy(prefix_schedule)
    eval_prefix.extend(action_added)

    if action_added:
        completion_start = we
    else:
        completion_start = next_window_start(ws, we, eval_state, ctx.job_ops, ctx.job_arrival)

    final_schedule = complete_with_greedy(
        ctx=ctx,
        state=eval_state,
        prefix_schedule=eval_prefix,
        current_time=completion_start,
        max_steps=args.max_windows,
    )
    final_valid, violations = check_schedule_feasibility(ctx.instance, final_schedule)
    final_makespan = makespan_of(final_schedule)

    if final_valid and math.isfinite(final_makespan):
        if math.isfinite(baseline_makespan) and baseline_makespan > EPS:
            makespan_reward = (baseline_makespan - final_makespan) / baseline_makespan
        else:
            makespan_reward = 0.0
        reward = args.valid_bonus + makespan_reward
    else:
        reward = -args.invalid_final_penalty

    if not parse_ok:
        reward -= args.invalid_json_penalty
    reward -= args.filtered_action_penalty * filtered_ops
    if no_progress:
        reward -= args.no_progress_penalty

    return Candidate(
        source=source,
        text=response_text,
        raw_text=raw_text,
        response_schedule=response_schedule,
        reward=float(reward),
        makespan=float(final_makespan),
        final_valid=bool(final_valid),
        parse_ok=bool(parse_ok),
        requested_ops=int(requested_ops),
        action_added=int(len(action_added)),
        filtered_ops=int(filtered_ops),
        no_progress=bool(no_progress),
        violations=violations,
    )


def local_priority_response(
    ready_ops: List[Dict[str, Any]],
    machine_names: List[str],
    mode: str,
    rng: random.Random,
) -> Dict[str, List[List[int]]]:
    response_schedule = empty_response_schedule(machine_names)
    items = list(ready_ops)

    def min_duration(item: Dict[str, Any]) -> float:
        cand = item.get("cand", {})
        if not isinstance(cand, dict) or not cand:
            return float("inf")
        return min(float(v) for v in cand.values())

    if mode == "spt":
        items.sort(key=lambda x: (min_duration(x), x["op"][0], x["op"][1]))
    elif mode == "lpt":
        items.sort(key=lambda x: (-min_duration(x), x["op"][0], x["op"][1]))
    elif mode == "random":
        rng.shuffle(items)

    for item in items:
        job_id, op_id = int(item["op"][0]), int(item["op"][1])
        cand = item.get("cand", {})
        eligible = [m for m in cand.keys() if m in response_schedule]
        if not eligible:
            continue
        if mode == "random":
            machine_name = rng.choice(eligible)
        else:
            machine_name = min(eligible, key=lambda m: float(cand[m]))
        response_schedule[machine_name].append([job_id, op_id])

    return response_schedule


def greedy_local_response(
    ctx: InstanceContext,
    state: RolloutState,
    ready_ops: List[Dict[str, Any]],
    ws: float,
    we: float,
) -> Dict[str, List[List[int]]]:
    state_copy = clone_state(state)
    added = greedy_fill_in_window(
        state=state_copy,
        ready_ops=ready_ops,
        already_assigned=[],
        op_index=ctx.op_index,
        machine_names=ctx.machine_names,
        ws=ws,
        we=we,
    )
    return response_from_added(ctx.machine_names, added)


def collect_candidates(
    ctx: InstanceContext,
    runner: Optional[ModelRunner],
    prompt: str,
    state: RolloutState,
    prefix_schedule: List[Dict[str, Any]],
    ws: float,
    we: float,
    ready_ops: List[Dict[str, Any]],
    rng: random.Random,
    args: argparse.Namespace,
) -> List[Candidate]:
    candidates: List[Candidate] = []
    seen_texts = set()
    baseline_makespan = baseline_makespan_from_state(ctx, state, prefix_schedule, ws, args.max_windows)

    def add_candidate(
        source: str,
        response_schedule: Dict[str, List[List[int]]],
        raw_text: str,
        parse_ok: bool,
    ) -> None:
        normalized_schedule = normalize_response_schedule(response_schedule, ctx.machine_names)
        response_text = response_schedule_to_text(normalized_schedule, ctx.machine_names)
        if response_text in seen_texts:
            return
        seen_texts.add(response_text)
        candidates.append(
            evaluate_candidate(
                ctx=ctx,
                base_state=state,
                prefix_schedule=prefix_schedule,
                ws=ws,
                we=we,
                ready_ops=ready_ops,
                response_schedule=normalized_schedule,
                response_text=response_text,
                raw_text=raw_text,
                source=source,
                parse_ok=parse_ok,
                baseline_makespan=baseline_makespan,
                args=args,
            )
        )

    if args.num_model_samples > 0:
        if runner is None:
            raise ValueError("--num-model-samples > 0 requires a loaded ModelRunner.")
        for sample_idx in range(args.num_model_samples):
            try:
                raw_text, response_obj = runner.generate_action(prompt)
            except Exception as exc:
                logger.warning("Model generation failed at sample %d: %s", sample_idx, exc)
                continue

            response_schedule = _parse_response_schedule(response_obj)
            add_candidate(
                source=f"model_sample_{sample_idx}",
                response_schedule=response_schedule,
                raw_text=raw_text,
                parse_ok=response_obj is not None,
            )

    if args.include_rule_candidates:
        add_candidate(
            source="local_greedy",
            response_schedule=greedy_local_response(ctx, state, ready_ops, ws, we),
            raw_text="",
            parse_ok=True,
        )
        for mode in ("spt", "lpt"):
            add_candidate(
                source=f"local_{mode}",
                response_schedule=local_priority_response(ready_ops, ctx.machine_names, mode, rng),
                raw_text="",
                parse_ok=True,
            )

    for random_idx in range(args.num_random_candidates):
        add_candidate(
            source=f"local_random_{random_idx}",
            response_schedule=local_priority_response(ready_ops, ctx.machine_names, "random", rng),
            raw_text="",
            parse_ok=True,
        )

    return candidates


def select_dpo_pair(candidates: List[Candidate], margin: float) -> Optional[Tuple[Candidate, Candidate]]:
    if len(candidates) < 2:
        return None

    chosen_pool = [c for c in candidates if c.final_valid and c.parse_ok and c.action_added > 0]
    if not chosen_pool:
        chosen_pool = [c for c in candidates if c.final_valid and c.parse_ok]
    if not chosen_pool:
        chosen_pool = [c for c in candidates if c.final_valid]
    if not chosen_pool:
        return None

    chosen = max(chosen_pool, key=lambda c: (c.reward, -c.makespan, c.action_added))
    rejected_pool = [
        c
        for c in candidates
        if c.text != chosen.text and chosen.reward - c.reward >= margin
    ]
    if not rejected_pool:
        return None

    feasible_rejected = [c for c in rejected_pool if c.final_valid and c.parse_ok]
    if feasible_rejected:
        rejected_pool = feasible_rejected

    rejected = min(rejected_pool, key=lambda c: (c.reward, c.makespan))
    return chosen, rejected


def apply_response_to_real_state(
    ctx: InstanceContext,
    state: RolloutState,
    prefix_schedule: List[Dict[str, Any]],
    response_schedule: Dict[str, List[List[int]]],
    ready_ops: List[Dict[str, Any]],
    ws: float,
    we: float,
) -> int:
    added, _ = apply_window_action(
        state=state,
        response_schedule=response_schedule,
        ready_ops=ready_ops,
        op_index=ctx.op_index,
        job_ops=ctx.job_ops,
        machine_names=ctx.machine_names,
        ws=ws,
        we=we,
    )
    prefix_schedule.extend(added)
    return len(added)


def advance_with_greedy_if_needed(
    ctx: InstanceContext,
    state: RolloutState,
    prefix_schedule: List[Dict[str, Any]],
    ready_ops: List[Dict[str, Any]],
    ws: float,
    we: float,
) -> int:
    added = greedy_fill_in_window(
        state=state,
        ready_ops=ready_ops,
        already_assigned=[],
        op_index=ctx.op_index,
        machine_names=ctx.machine_names,
        ws=ws,
        we=we,
    )
    prefix_schedule.extend(added)
    return len(added)


def generate_pairs_for_instance(
    instance: Dict[str, Any],
    runner: Optional[ModelRunner],
    instance_file: str,
    instance_index: int,
    rng: random.Random,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    ctx = build_context(instance)
    if ctx is None:
        return []

    state = initial_state(ctx)
    ws = min(ctx.job_arrival.values()) if ctx.job_arrival else 0.0
    prefix_schedule: List[Dict[str, Any]] = []
    pairs: List[Dict[str, Any]] = []

    for win_idx in range(args.max_windows):
        if all_done(state, ctx.job_ops):
            break
        if args.max_pairs_per_instance is not None and len(pairs) >= args.max_pairs_per_instance:
            break

        we = ws + args.window_size
        ready_ops = ready_ops_from_state(state, ctx.op_index, ctx.job_ops, ctx.job_arrival, ws)
        if not ready_ops:
            ws = next_window_start(ws, we, state, ctx.job_ops, ctx.job_arrival)
            continue

        prompt_instance = {
            "ws": round(ws, 6),
            "we": round(we, 6),
            "machine_release": {
                k: round(v, 6)
                for k, v in machine_release_from_state(ctx.machine_names, state.machine_available, ws).items()
            },
            "ready_ops": ready_ops,
        }
        prompt = format_scheduler_prompt(prompt_instance)

        candidates = collect_candidates(
            ctx=ctx,
            runner=runner,
            prompt=prompt,
            state=state,
            prefix_schedule=prefix_schedule,
            ws=ws,
            we=we,
            ready_ops=ready_ops,
            rng=rng,
            args=args,
        )
        pair = select_dpo_pair(candidates, args.margin)

        chosen: Optional[Candidate] = None
        if pair is not None:
            chosen, rejected = pair
            pairs.append(
                {
                    "prompt": prompt,
                    "chosen": chosen.text,
                    "rejected": rejected.text,
                    "reward_chosen": chosen.reward,
                    "reward_rejected": rejected.reward,
                    "makespan_chosen": chosen.makespan,
                    "makespan_rejected": rejected.makespan,
                    "chosen_source": chosen.source,
                    "rejected_source": rejected.source,
                    "chosen_action_added": chosen.action_added,
                    "rejected_action_added": rejected.action_added,
                    "chosen_filtered_ops": chosen.filtered_ops,
                    "rejected_filtered_ops": rejected.filtered_ops,
                    "instance_file": instance_file,
                    "instance_index": instance_index,
                    "window_idx": win_idx,
                    "ws": round(ws, 6),
                    "we": round(we, 6),
                    "ready_count": len(ready_ops),
                }
            )

        advanced = 0
        if chosen is not None:
            advanced = apply_response_to_real_state(
                ctx=ctx,
                state=state,
                prefix_schedule=prefix_schedule,
                response_schedule=chosen.response_schedule,
                ready_ops=ready_ops,
                ws=ws,
                we=we,
            )
        if advanced == 0:
            advanced = advance_with_greedy_if_needed(ctx, state, prefix_schedule, ready_ops, ws, we)

        if advanced == 0:
            ws = next_window_start(ws, we, state, ctx.job_ops, ctx.job_arrival)
        else:
            ws = we

    return pairs


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    if args.window_size <= 0:
        raise ValueError("--window-size must be > 0.")
    if args.num_model_samples < 0:
        raise ValueError("--num-model-samples must be >= 0.")
    if args.num_random_candidates < 0:
        raise ValueError("--num-random-candidates must be >= 0.")
    if args.num_model_samples == 0 and args.num_random_candidates == 0 and not args.include_rule_candidates:
        raise ValueError(
            "No candidate source enabled. Use rule candidates, random candidates, or --num-model-samples > 0."
        )

    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    logger.info("CUDA_VISIBLE_DEVICES=%s", os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"))

    rng = random.Random(args.seed)
    output_path = Path(args.output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    runner: Optional[ModelRunner] = None
    if args.num_model_samples > 0:
        logger.info("Loading SFT model because --num-model-samples=%d", args.num_model_samples)
        runner = ModelRunner(
            model_path=args.model_path,
            torch_dtype=_dtype_from_str(args.torch_dtype),
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            device_map_mode=args.device_map_mode,
        )
    else:
        logger.info("Skipping SFT model loading; using rule/random candidates only.")

    instance_files = collect_instance_files(args.instance_path)
    if args.max_instances is not None:
        instance_files = instance_files[: args.max_instances]
    if not instance_files:
        raise FileNotFoundError(f"No instance json found in: {args.instance_path}")

    written = 0
    seen_pairs = set()
    with output_path.open("w", encoding="utf-8") as writer:
        for fp in instance_files:
            if args.max_pairs is not None and written >= args.max_pairs:
                break
            logger.info("Processing instance source: %s", fp)

            try:
                raw_instances = load_instances_from_file(fp)
            except Exception as exc:
                logger.warning("Skip %s: %s", fp, exc)
                continue

            for instance_index, raw in enumerate(raw_instances):
                if args.max_pairs is not None and written >= args.max_pairs:
                    break
                try:
                    instance = canonicalize_instance(raw)
                except Exception as exc:
                    logger.warning("Skip %s[%d], canonicalize failed: %s", fp, instance_index, exc)
                    continue

                pairs = generate_pairs_for_instance(
                    instance=instance,
                    runner=runner,
                    instance_file=str(fp),
                    instance_index=instance_index,
                    rng=rng,
                    args=args,
                )

                for row in pairs:
                    if args.max_pairs is not None and written >= args.max_pairs:
                        break
                    key = (row["prompt"], row["chosen"], row["rejected"])
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1

                logger.info("Generated %d pair(s) from %s[%d]", len(pairs), fp.name, instance_index)

    logger.info("Saved %d DPO pair(s) to %s", written, output_path)


if __name__ == "__main__":
    main()
