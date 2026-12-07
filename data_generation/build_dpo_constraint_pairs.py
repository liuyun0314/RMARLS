"""
Generate constraint-aware DPO pairs for the scheduler agent.

For every scheduler sample in an existing SFT JSONL, this script builds:
1) a feasible schedule (chosen)
2) an infeasible schedule that violates precedence inside a job (rejected)
3) an infeasible schedule that introduces a machine-time overlap (rejected)
4) an optional "heavy" infeasible schedule with severe machine conflicts
   (multiple operations overlapping on the same machine) (rejected)

Each output line is a DPO pair:
    {"prompt": <text>, "chosen": <json str>, "rejected": <json str>, "tools": []}

Defaults align with the 7B Swift SFT pipeline:
    input  -> data_generation/sft_data3.jsonl
    output -> data_generation/dpo_constraint_pairs.jsonl

Usage:
    python -m data_generation.build_dpo_constraint_pairs \\
        --input data_generation/sft_data3.jsonl \\
        --output data_generation/dpo_constraint_pairs.jsonl \\
        --max-samples 200
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

# repo root on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# local imports
from data_generation.agent_templates import build_prompt  # noqa: E402
from data_generation.schemas import AgentRole  # noqa: E402
from data_generation.build_sft_dataset import SFTDatasetBuilder  # noqa: E402


# -------------------------
# Basic schedule utilities
# -------------------------
def _safe_duration(op: Dict[str, Any]) -> float:
    """Return duration if present, otherwise derive from end-start."""
    if "duration" in op:
        try:
            return float(op["duration"])
        except Exception:
            pass
    start = _get_start(op)
    end = _get_end(op)
    return max(0.0, end - start)


def _get_machine(op: Dict[str, Any]) -> Any:
    return op.get("assignedMachine") or op.get("machine_id") or op.get("machine")


def _get_start(op: Dict[str, Any]) -> float:
    try:
        return float(op.get("begin_time", op.get("start_time", 0)))
    except Exception:
        return 0.0


def _get_end(op: Dict[str, Any]) -> float:
    try:
        return float(op.get("end_time", op.get("finish_time", 0)))
    except Exception:
        return 0.0


def _set_start_end(op: Dict[str, Any], start: float, end: float) -> None:
    """Update both begin_time/start_time and end_time for consistency."""
    op["begin_time"] = start
    op["start_time"] = start
    op["end_time"] = end


def _recalc_makespan(schedule: List[Dict[str, Any]]) -> float:
    return max((_get_end(op) for op in schedule), default=0.0)


# -------------------------
# Feasible schedule recovery
# -------------------------
def _ensure_feasible_schedule(
    record_output: Any,
    jobs: List[Dict[str, Any]],
    machines: List[Dict[str, Any]],
    builder: SFTDatasetBuilder,
) -> Dict[str, Any] | None:
    """
    Parse a record's output; if invalid or unparsable, regenerate with heuristic scheduler.
    返回结构类似: {"schedule": [...], "makespan": ...}
    """
    schedule_obj: Dict[str, Any] | None = None
    if isinstance(record_output, str):
        try:
            schedule_obj = json.loads(record_output)
        except Exception:
            schedule_obj = None
    elif isinstance(record_output, dict):
        schedule_obj = record_output

    if schedule_obj and isinstance(schedule_obj.get("schedule"), list):
        return schedule_obj

    # fallback: regenerate
    return builder._generate_schedule(jobs, machines)  # pylint: disable=protected-access


# -------------------------
# Precedence violation
# -------------------------
def _violate_precedence(schedule: List[Dict[str, Any]]) -> List[Dict[str, Any]] | None:
    """Move a successor before its predecessor to break precedence."""
    by_job: Dict[Any, List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, op in enumerate(schedule):
        jid = op.get("idJob") or op.get("job_id")
        by_job.setdefault(jid, []).append((idx, op))

    for ops in by_job.values():
        if len(ops) < 2:
            continue
        # 按工序序号排序（idOperation / operation_id）
        ops_sorted = sorted(
            ops,
            key=lambda x: x[1].get("idOperation", x[1].get("operation_id", 0)),
        )
        for i in range(1, len(ops_sorted)):
            prev_idx, prev = ops_sorted[i - 1]
            curr_idx, curr = ops_sorted[i]
            prev_end = _get_end(prev)
            duration = _safe_duration(curr)

            # 人为地把后继工序往前挪，使其有机会在前驱之前开始
            new_start = max(0.0, _get_start(prev) - duration * 0.2)
            if new_start >= prev_end:
                new_start = max(0.0, prev_end - duration * 0.5)

            new_end = new_start + duration
            broken = copy.deepcopy(schedule)
            _set_start_end(broken[curr_idx], new_start, new_end)
            return broken

    return None


# -------------------------
# Light machine conflict
# -------------------------
def _violate_machine_conflict(schedule: List[Dict[str, Any]]) -> List[Dict[str, Any]] | None:
    """Overlap two operations on the same machine to break resource exclusivity."""
    by_machine: Dict[Any, List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, op in enumerate(schedule):
        mach = _get_machine(op)
        by_machine.setdefault(mach, []).append((idx, op))

    for ops in by_machine.values():
        if len(ops) < 2:
            continue
        ops_sorted = sorted(ops, key=lambda x: _get_start(x[1]))
        first_idx, first = ops_sorted[0]
        second_idx, second = ops_sorted[1]
        start_overlap = _get_start(first)
        duration_second = _safe_duration(second)
        new_end = start_overlap + duration_second

        broken = copy.deepcopy(schedule)
        _set_start_end(broken[second_idx], start_overlap, new_end)
        return broken

    return None


# -------------------------
# Heavy machine conflict
# -------------------------
def _violate_heavy_machine_conflict(
    schedule: List[Dict[str, Any]],
    max_machines: int = 3,
) -> List[Dict[str, Any]] | None:
    """
    构造“严重机器冲突”的不可行解：
    - 在若干台机器上（最多 max_machines 台）
    - 将这些机器上的多道工序全部压缩到高度重叠的时间窗口内，
      使得同一台机器上有 3+ 道工序在同一时间段运行。

    这样生成的 rejected 更接近实际模型中容易犯的“大规模机器冲突”模式。
    """
    by_machine: Dict[Any, List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, op in enumerate(schedule):
        mach = _get_machine(op)
        by_machine.setdefault(mach, []).append((idx, op))

    # 选出“操作数量多”的机器，优先在这些机器上制造严重冲突
    candidate: List[Tuple[Any, List[Tuple[int, Dict[str, Any]]]]] = [
        (m, ops) for m, ops in by_machine.items() if len(ops) >= 3
    ]
    if not candidate:
        return None

    # 按操作数量排序，选前 max_machines 台
    candidate.sort(key=lambda x: len(x[1]), reverse=True)
    selected = candidate[:max_machines]

    broken = copy.deepcopy(schedule)

    for m, ops in selected:
        # 按机器内开始时间排序
        ops_sorted = sorted(ops, key=lambda x: _get_start(x[1]))
        base_idx, base_op = ops_sorted[0]
        base_start = _get_start(base_op)

        # 将该机器上的所有后续操作都“挤”到同一时间窗口附近
        for i in range(1, len(ops_sorted)):
            idx_i, op_i = ops_sorted[i]
            dur_i = _safe_duration(op_i)
            new_start = base_start  # 全都从 base_start 开始
            new_end = new_start + dur_i
            _set_start_end(broken[idx_i], new_start, new_end)

    return broken


# -------------------------
# Iterate SFT records
# -------------------------
def _iter_scheduler_records(
    path: Path, max_samples: int | None = None
) -> Iterable[Dict[str, Any]]:
    """Yield scheduler records from an SFT JSONL."""
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("role") != AgentRole.SCHEDULER.value:
                continue
            yield rec
            count += 1
            if max_samples is not None and count >= max_samples:
                break


# -------------------------
# Main builder
# -------------------------
def build_pairs(
    input_path: Path,
    output_path: Path,
    max_samples: int | None = None,
) -> int:
    """
    主构造函数：从 SFT 调度样本中生成 DPO pairs.

    对每个可行调度，最多生成 3 条 pair：
      1) chosen vs precedence_violation
      2) chosen vs light_machine_conflict
      3) chosen vs heavy_machine_conflict（如果能构造出来）
    """
    builder = SFTDatasetBuilder()
    written = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as wf:
        for rec in _iter_scheduler_records(input_path, max_samples):
            input_instance = rec.get("input_instance") or {}
            jobs = input_instance.get("jobs", [])
            machines = input_instance.get("machines", [])

            feasible = _ensure_feasible_schedule(rec.get("output"), jobs, machines, builder)
            if not feasible or not feasible.get("schedule"):
                continue

            prompt = build_prompt(AgentRole.SCHEDULER, input_instance)

            precedence_sched = _violate_precedence(feasible["schedule"])
            machine_sched = _violate_machine_conflict(feasible["schedule"])
            heavy_machine_sched = _violate_heavy_machine_conflict(feasible["schedule"])

            # 至少要能构造前两种负例，否则这个样本跳过
            if not precedence_sched or not machine_sched:
                continue

            feasible_text = json.dumps(
                {"schedule": feasible["schedule"], "makespan": feasible.get("makespan")},
                ensure_ascii=False,
            )
            prec_text = json.dumps(
                {"schedule": precedence_sched, "makespan": _recalc_makespan(precedence_sched)},
                ensure_ascii=False,
            )
            machine_text = json.dumps(
                {"schedule": machine_sched, "makespan": _recalc_makespan(machine_sched)},
                ensure_ascii=False,
            )

            # 1) precedence violation 负例
            wf.write(
                json.dumps(
                    {"prompt": prompt, "chosen": feasible_text, "rejected": prec_text, "tools": []},
                    ensure_ascii=False,
                )
                + "\n"
            )
            # 2) 轻度机器冲突负例
            wf.write(
                json.dumps(
                    {"prompt": prompt, "chosen": feasible_text, "rejected": machine_text, "tools": []},
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 2

            # 3) 若能构造 heavy machine conflict，再加一条“重度冲突”负例
            if heavy_machine_sched:
                heavy_text = json.dumps(
                    {
                        "schedule": heavy_machine_sched,
                        "makespan": _recalc_makespan(heavy_machine_sched),
                    },
                    ensure_ascii=False,
                )
                wf.write(
                    json.dumps(
                        {
                            "prompt": prompt,
                            "chosen": feasible_text,
                            "rejected": heavy_text,
                            "tools": [],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1

    return written


# -------------------------
# CLI
# -------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从SFT调度样本生成约束对比的DPO数据（可行 vs 不可行）"
    )
    default_in = PROJECT_ROOT / "data_generation" / "sft_data3.jsonl"
    default_out = PROJECT_ROOT / "data_generation" / "dpo_constraint_pairs2.jsonl"
    parser.add_argument(
        "--input",
        type=Path,
        default=default_in,
        help="SFT调度数据（JSONL，role=scheduler）路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_out,
        help="DPO 对数据输出路径(JSONL)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="最多处理的调度样本数量（默认全量）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total = build_pairs(args.input, args.output, args.max_samples)
    print(f"[DPO Builder] Wrote {total} pairs to {args.output}")


if __name__ == "__main__":
    main()






# """
# Generate constraint-aware DPO pairs for the scheduler agent.
#
# For every scheduler sample in an existing SFT JSONL, this script builds:
# 1) a feasible schedule (chosen)
# 2) an infeasible schedule that violates precedence inside a job (rejected)
# 3) an infeasible schedule that introduces a machine-time overlap (rejected)
#
# Each output line is a DPO pair:
#     {"prompt": <text>, "chosen": <json str>, "rejected": <json str>}
#
# Defaults align with the 7B Swift SFT pipeline:
#     input  -> data_generation/sft_data3.jsonl
#     output -> data_generation/dpo_constraint_pairs.jsonl
#
# Usage:
#     python -m data_generation.build_dpo_constraint_pairs \\
#         --input data_generation/sft_data3.jsonl \\
#         --output data_generation/dpo_constraint_pairs.jsonl \\
#         --max-samples 200
# """
#
# from __future__ import annotations
#
# import argparse
# import copy
# import json
# import sys
# from pathlib import Path
# from typing import Any, Dict, Iterable, List, Tuple
#
# # repo root on sys.path
# PROJECT_ROOT = Path(__file__).resolve().parent.parent
# if str(PROJECT_ROOT) not in sys.path:
#     sys.path.append(str(PROJECT_ROOT))
#
# # local imports
# from data_generation.agent_templates import build_prompt  # noqa: E402
# from data_generation.schemas import AgentRole  # noqa: E402
# from data_generation.build_sft_dataset import SFTDatasetBuilder  # noqa: E402
#
#
# def _safe_duration(op: Dict[str, Any]) -> float:
#     """Return duration if present, otherwise derive from end-start."""
#     if "duration" in op:
#         try:
#             return float(op["duration"])
#         except Exception:
#             pass
#     start = _get_start(op)
#     end = _get_end(op)
#     return max(0.0, end - start)
#
#
# def _get_machine(op: Dict[str, Any]) -> Any:
#     return op.get("assignedMachine") or op.get("machine_id") or op.get("machine")
#
#
# def _get_start(op: Dict[str, Any]) -> float:
#     try:
#         return float(op.get("begin_time", op.get("start_time", 0)))
#     except Exception:
#         return 0.0
#
#
# def _get_end(op: Dict[str, Any]) -> float:
#     try:
#         return float(op.get("end_time", op.get("finish_time", 0)))
#     except Exception:
#         return 0.0
#
#
# def _set_start_end(op: Dict[str, Any], start: float, end: float) -> None:
#     """Update both begin_time/start_time and end_time for consistency."""
#     op["begin_time"] = start
#     op["start_time"] = start
#     op["end_time"] = end
#
#
# def _ensure_feasible_schedule(
#     record_output: Any,
#     jobs: List[Dict[str, Any]],
#     machines: List[Dict[str, Any]],
#     builder: SFTDatasetBuilder,
# ) -> Dict[str, Any] | None:
#     """Parse a record's output; if invalid, regenerate with heuristic scheduler."""
#     schedule_obj: Dict[str, Any] | None = None
#     if isinstance(record_output, str):
#         try:
#             schedule_obj = json.loads(record_output)
#         except Exception:
#             schedule_obj = None
#     elif isinstance(record_output, dict):
#         schedule_obj = record_output
#
#     if schedule_obj and isinstance(schedule_obj.get("schedule"), list):
#         return schedule_obj
#
#     # fallback: regenerate
#     return builder._generate_schedule(jobs, machines)  # pylint: disable=protected-access
#
#
# def _violate_precedence(schedule: List[Dict[str, Any]]) -> List[Dict[str, Any]] | None:
#     """Move a successor before its predecessor to break precedence."""
#     by_job: Dict[Any, List[Tuple[int, Dict[str, Any]]]] = {}
#     for idx, op in enumerate(schedule):
#         jid = op.get("idJob") or op.get("job_id")
#         by_job.setdefault(jid, []).append((idx, op))
#
#     for ops in by_job.values():
#         if len(ops) < 2:
#             continue
#         ops_sorted = sorted(ops, key=lambda x: x[1].get("idOperation", x[1].get("operation_id", 0)))
#         for i in range(1, len(ops_sorted)):
#             prev_idx, prev = ops_sorted[i - 1]
#             curr_idx, curr = ops_sorted[i]
#             prev_end = _get_end(prev)
#             duration = _safe_duration(curr)
#
#             new_start = max(0.0, _get_start(prev) - duration * 0.2)
#             if new_start >= prev_end:
#                 new_start = max(0.0, prev_end - duration * 0.5)
#
#             new_end = new_start + duration
#             broken = copy.deepcopy(schedule)
#             _set_start_end(broken[curr_idx], new_start, new_end)
#             return broken
#
#     return None
#
#
# def _violate_machine_conflict(schedule: List[Dict[str, Any]]) -> List[Dict[str, Any]] | None:
#     """Overlap two operations on the same machine to break resource exclusivity."""
#     by_machine: Dict[Any, List[Tuple[int, Dict[str, Any]]]] = {}
#     for idx, op in enumerate(schedule):
#         mach = _get_machine(op)
#         by_machine.setdefault(mach, []).append((idx, op))
#
#     for ops in by_machine.values():
#         if len(ops) < 2:
#             continue
#         ops_sorted = sorted(ops, key=lambda x: _get_start(x[1]))
#         first_idx, first = ops_sorted[0]
#         second_idx, second = ops_sorted[1]
#         start_overlap = _get_start(first)
#         duration_second = _safe_duration(second)
#         new_end = start_overlap + duration_second
#
#         broken = copy.deepcopy(schedule)
#         _set_start_end(broken[second_idx], start_overlap, new_end)
#         return broken
#
#     return None
#
#
# def _recalc_makespan(schedule: List[Dict[str, Any]]) -> float:
#     return max((_get_end(op) for op in schedule), default=0.0)
#
#
# def _iter_scheduler_records(
#     path: Path, max_samples: int | None = None
# ) -> Iterable[Dict[str, Any]]:
#     """Yield scheduler records from an SFT JSONL."""
#     count = 0
#     with path.open("r", encoding="utf-8") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             try:
#                 rec = json.loads(line)
#             except Exception:
#                 continue
#             if rec.get("role") != AgentRole.SCHEDULER.value:
#                 continue
#             yield rec
#             count += 1
#             if max_samples is not None and count >= max_samples:
#                 break
#
#
# def build_pairs(
#     input_path: Path,
#     output_path: Path,
#     max_samples: int | None = None,
# ) -> int:
#     """Main builder: write DPO pairs to output_path."""
#     builder = SFTDatasetBuilder()
#     written = 0
#
#     output_path.parent.mkdir(parents=True, exist_ok=True)
#     with output_path.open("w", encoding="utf-8") as wf:
#         for rec in _iter_scheduler_records(input_path, max_samples):
#             input_instance = rec.get("input_instance") or {}
#             jobs = input_instance.get("jobs", [])
#             machines = input_instance.get("machines", [])
#
#             feasible = _ensure_feasible_schedule(rec.get("output"), jobs, machines, builder)
#             if not feasible or not feasible.get("schedule"):
#                 continue
#
#             prompt = build_prompt(AgentRole.SCHEDULER, input_instance)
#             precedence_sched = _violate_precedence(feasible["schedule"])
#             machine_sched = _violate_machine_conflict(feasible["schedule"])
#             if not precedence_sched or not machine_sched:
#                 continue
#
#             feasible_text = json.dumps(
#                 {"schedule": feasible["schedule"], "makespan": feasible.get("makespan")},
#                 ensure_ascii=False,
#             )
#             prec_text = json.dumps(
#                 {"schedule": precedence_sched, "makespan": _recalc_makespan(precedence_sched)},
#                 ensure_ascii=False,
#             )
#             machine_text = json.dumps(
#                 {"schedule": machine_sched, "makespan": _recalc_makespan(machine_sched)},
#                 ensure_ascii=False,
#             )
#
#             wf.write(
#                 json.dumps(
#                     {"prompt": prompt, "chosen": feasible_text, "rejected": prec_text, "tools": []},
#                     ensure_ascii=False,
#                 )
#                 + "\n"
#             )
#             wf.write(
#                 json.dumps(
#                     {"prompt": prompt, "chosen": feasible_text, "rejected": machine_text, "tools": []},
#                     ensure_ascii=False,
#                 )
#                 + "\n"
#             )
#             written += 2
#
#     return written
#
#
# def parse_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser(
#         description="从SFT调度样本生成约束对比的DPO数据（可行 vs 不可行）"
#     )
#     default_in = PROJECT_ROOT / "data_generation" / "sft_data3.jsonl"
#     default_out = PROJECT_ROOT / "data_generation" / "dpo_constraint_pairs.jsonl"
#     parser.add_argument(
#         "--input",
#         type=Path,
#         default=default_in,
#         help="SFT调度数据（JSONL，role=scheduler）路径",
#     )
#     parser.add_argument(
#         "--output",
#         type=Path,
#         default=default_out,
#         help="DPO 对数据输出路径(JSONL)",
#     )
#     parser.add_argument(
#         "--max-samples",
#         type=int,
#         default=None,
#         help="最多处理的调度样本数量（默认全量）",
#     )
#     return parser.parse_args()
#
#
# def main() -> None:
#     args = parse_args()
#     total = build_pairs(args.input, args.output, args.max_samples)
#     print(f"[DPO Builder] Wrote {total} pairs to {args.output}")
#
#
# if __name__ == "__main__":
#     main()
