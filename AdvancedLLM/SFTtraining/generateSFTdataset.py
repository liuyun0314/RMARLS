"""
基于规则调度器生成 Scheduler-Generator 的 SFT 数据（时间窗口版本）

相较于旧版“完整调度方案 -> 单条样本”，本版本改为：
1. 先用规则调度器生成完整调度方案；
2. 再将完整调度方案切分成多个时间窗口；
3. 每个时间窗口生成一条 Scheduler-Generator 的 SFT 样本。

输出样本格式：
{
  "prompt": "...",
  "response": "{\"schedule\":{\"M0\":[[1,0],[2,1]],\"M1\":[[0,2]]}}"
}
"""

import argparse
import json
import logging
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional, TypedDict, Callable, Any, cast, Union, Set
import heapq
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str((Path(__file__).resolve().parent.parent / "data").resolve()))

from AdvancedLLM.config import DATA_DIR

logger = logging.getLogger(__name__)

RulePriorityFn = Callable[[int, Dict, float], float]


# =========================
# Prompt template
# =========================

SYSTEM_PREFIX = "<|role:scheduler|>"

INSTRUCTION = """You are a scheduling agent (Scheduler-Generator) for the Dynamic Flexible Job Shop Scheduling Problem.

Task:
At decision time ws for the current event window [ws, we), generate a local schedule action.

Input fields:
- ws: start time of the current scheduling window
- we: end time of the current scheduling window
- machine_release: for each machine, the remaining time from ws until the machine becomes available
- ready_ops: operations that are already ready at ws (arrived and predecessors completed). In this event-driven setting, each job contributes at most one frontier operation. Each operation includes candidate machines and processing times.

Requirements:
- Only schedule operations from ready_ops
- Each operation can appear at most once
- Each operation must be assigned to one of its candidate machines
- Respect machine release and capacity: on each machine m, the first scheduled operation cannot start earlier than ws + machine_release[m], and operations on the same machine must be non-overlapping and sequential
- The output schedule must contain only operations whose start time is within [ws, we)
- The output schedule is a subset of ready_ops that are started in this window
- Do not output begin_time, end_time, makespan, or explanations
"""

FORMAT_SPEC = """You must output a valid JSON object only.
Do not include any explanation, extra text, or markdown.

Output format:
{
  "schedule": {
    "M0": [[job_id, operation_id], ...],
    "M1": [[job_id, operation_id], ...]
  }
}
"""

def format_scheduler_prompt(instance_data: dict) -> str:
    input_json = json.dumps(instance_data, ensure_ascii=False, separators=(",", ":"))
    prompt = (
        f"{SYSTEM_PREFIX}\n"
        f"{INSTRUCTION}\n\n"
        f"Input:\n{input_json}\n\n"
        f"Format:\n{FORMAT_SPEC}\n\n"
        f"Output:\n"
    )
    return prompt


# =========================
# Utilities
# =========================

def normalize_structure(data):
    """移除键名中的空白和冗余引号，递归处理嵌套结构。"""
    if isinstance(data, dict):
        normalized = {}
        for key, value in data.items():
            new_key = key
            if isinstance(key, str):
                new_key = key.strip()
                if new_key.startswith('"') and new_key.endswith('"') and len(new_key) >= 2:
                    new_key = new_key[1:-1]
            normalized[new_key] = normalize_structure(value)
        return normalized
    if isinstance(data, list):
        return [normalize_structure(item) for item in data]
    return data


def normalize_key(key: str) -> str:
    new_key = key.strip()
    if new_key.startswith('"') and new_key.endswith('"') and len(new_key) >= 2:
        new_key = new_key[1:-1]
    new_key = new_key.strip()
    new_key = new_key.replace("\n", "").replace("\r", "")
    return new_key


def safe_get(entity: Any, key: str, default=None):
    if not isinstance(entity, dict):
        return default
    if key in entity:
        return entity[key]
    for raw_key, value in entity.items():
        if isinstance(raw_key, str) and normalize_key(raw_key) == key:
            return value
    return default


def _to_number(value: Union[str, int, float, None], default: float = 0.0) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            try:
                return float(cleaned)
            except ValueError:
                return float(default)
    return float(default)


def _to_int(value: Union[str, int, float, None], default: Optional[int] = 0) -> Optional[int]:
    if value is None:
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            try:
                return int(float(cleaned))
            except ValueError:
                return default
    return default


def canonicalize_instance(raw_data: Dict) -> Dict:
    """
    统一实例格式，尽量复用你原始代码中的字段风格：
    jobs -> operations -> cMachines
    machines -> Mname
    """
    normalized = normalize_structure(raw_data)

    jobs = []
    machine_name_set = set()

    raw_jobs = safe_get(normalized, "jobs", [])
    if isinstance(raw_jobs, list):
        for job in raw_jobs:
            if not isinstance(job, dict):
                continue

            job_id = safe_get(job, "idJob")
            if job_id is None:
                continue
            job_id = _to_int(job_id, default=None)
            if job_id is None:
                continue

            job_due_date = _to_number(
                safe_get(job, "due_date", safe_get(job, "DueDate", 0)),
                0,
            )
            job_weight = _to_number(safe_get(job, "weight", 1.0), 1.0)

            operations_clean: List[Dict] = []
            raw_operations = safe_get(job, "operations", safe_get(job, "operation_list", []))
            if isinstance(raw_operations, list):
                for idx, operation in enumerate(raw_operations):
                    if not isinstance(operation, dict):
                        continue

                    machines_raw = safe_get(operation, "cMachines", safe_get(operation, "candidates", {}))
                    if not isinstance(machines_raw, dict) or not machines_raw:
                        continue

                    machines_clean = {}
                    for machine_key, duration in machines_raw.items():
                        machine_name = str(machine_key).strip()
                        if not machine_name:
                            continue
                        try:
                            duration_val = float(duration)
                        except (TypeError, ValueError):
                            continue
                        machines_clean[machine_name] = duration_val
                        machine_name_set.add(machine_name)

                    if not machines_clean:
                        continue

                    op_id = safe_get(operation, "idOperation", safe_get(operation, "idOpertion"))
                    op_id = _to_int(op_id, idx)

                    op_name = safe_get(operation, "operationName")
                    if not isinstance(op_name, str) or not op_name.strip():
                        op_name = f"O{job_id}{op_id}"
                    else:
                        op_name = op_name.strip()

                    operations_clean.append(
                        {
                            "idJob": job_id,
                            "idOperation": op_id,
                            "operationName": op_name,
                            "cMachines": machines_clean,
                            # Keep operation-level due date for EDD-style priorities.
                            "due_date": _to_number(
                                safe_get(operation, "due_date", safe_get(operation, "DueDate", job_due_date)),
                                job_due_date,
                            ),
                            "weight": _to_number(safe_get(operation, "weight", job_weight), job_weight),
                        }
                    )

            if not operations_clean:
                continue

            job_name = safe_get(job, "jobName", f"J{job_id}")
            if not isinstance(job_name, str) or not job_name.strip():
                job_name = f"J{job_id}"
            else:
                job_name = job_name.strip()

            jobs.append(
                {
                    "idJob": job_id,
                    "jobName": job_name,
                    "operations": sorted(operations_clean, key=lambda x: x["idOperation"]),
                    "AT": _to_number(safe_get(job, "AT", 0), 0),
                    "due_date": job_due_date,
                    "weight": job_weight,
                }
            )

    machines = []
    raw_machines = safe_get(normalized, "machines", [])
    if isinstance(raw_machines, list):
        for idx, machine in enumerate(raw_machines):
            if not isinstance(machine, dict):
                continue
            name = safe_get(machine, "Mname", safe_get(machine, "machineName", safe_get(machine, "name", None)))
            if name is None:
                name = f"M{idx}"
            name = str(name).strip()
            if not name:
                name = f"M{idx}"

            machines.append(
                {
                    "idMachine": _to_int(safe_get(machine, "idMachine", idx), idx),
                    "Mname": name,
                }
            )
            machine_name_set.add(name)

    if not machines and machine_name_set:
        for idx, name in enumerate(sorted(machine_name_set)):
            machines.append({"idMachine": idx, "Mname": name})
    elif machines and machine_name_set:
        existing_names = {str(safe_get(machine, "Mname")) for machine in machines}
        next_machine_id = (
            max(
                (
                    _to_int(safe_get(machine, "idMachine"), default=0)
                    for machine in machines
                    if isinstance(machine, dict)
                ),
                default=-1,
            )
            + 1
        )
        for offset, name in enumerate(sorted(machine_name_set - existing_names)):
            machines.append({"idMachine": next_machine_id + offset, "Mname": name})

    result = {k: v for k, v in normalized.items() if k not in {"jobs", "machines"}}
    result["jobs"] = sorted(jobs, key=lambda x: x["idJob"])
    result["machines"] = sorted(machines, key=lambda x: x["Mname"])
    return result


# =========================
# Scheduler
# =========================

@dataclass
class RuleStrategy:
    name: str
    priority_fn: RulePriorityFn


@dataclass
class ScheduleMetrics:
    makespan: float
    total_operations: int
    average_machine_utilization: float
    load_balance_factor: float


class ScheduleEntry(TypedDict):
    idJob: int
    idOperation: int
    operationName: str
    assignedMachine: str
    begin_time: float
    end_time: float
    duration: float


class RuleBasedScheduler:
    """使用指定规则生成完整调度方案。"""

    def __init__(self, instance_data: Dict, strategy: RuleStrategy):
        self.instance = instance_data
        self.strategy = strategy
        raw_jobs = safe_get(instance_data, "jobs", [])
        self.jobs = [job for job in raw_jobs if isinstance(job, dict)]
        raw_machines = safe_get(instance_data, "machines", [])
        self.machine_names = [
            safe_get(m, "Mname")
            for m in raw_machines
            if isinstance(m, dict) and safe_get(m, "Mname") is not None
        ]
        self.machine_availability = {name: 0.0 for name in self.machine_names}

        self.job_ready_time: Dict[int, float] = {}
        self.operations_pointer: Dict[int, int] = {}
        self.operations_map: Dict[int, List[Dict]] = {}
        self.total_operations = 0

        for job in self.jobs:
            job_id = safe_get(job, "idJob")
            if job_id is None:
                continue

            raw_ops = safe_get(job, "operations", [])
            if not isinstance(raw_ops, list):
                continue

            valid_ops = [
                op
                for op in raw_ops
                if isinstance(op, dict)
                and isinstance(safe_get(op, "cMachines"), dict)
                and safe_get(op, "cMachines")
            ]

            if not valid_ops:
                continue

            self.job_ready_time[job_id] = float(safe_get(job, "AT", 0))
            self.operations_pointer[job_id] = 0
            self.operations_map[job_id] = sorted(valid_ops, key=lambda x: x["idOperation"])
            self.total_operations += len(valid_ops)

        self.active_flag = {job_id: False for job_id in self.operations_map.keys()}
        self.job_due_dates = {
            job_id: float(
                next(
                    (
                        safe_get(job, "due_date", float("inf"))
                        for job in self.jobs
                        if safe_get(job, "idJob") == job_id
                    ),
                    float("inf"),
                )
            )
            for job_id in self.operations_map.keys()
        }

    def generate(self) -> Tuple[List[ScheduleEntry], ScheduleMetrics]:
        schedule: List[ScheduleEntry] = []
        ready_heap: List[Tuple[float, float, int, Dict]] = []

        if not self.job_ready_time:
            return schedule, ScheduleMetrics(0.0, 0, 0.0, 0.0)

        current_time = min(self.job_ready_time.values())

        while len(schedule) < self.total_operations:
            self._activate_ready_operations(current_time, ready_heap)

            if not ready_heap:
                future_times = [
                    self.job_ready_time[job_id]
                    for job_id, idx in self.operations_pointer.items()
                    if idx < len(self.operations_map[job_id])
                ]
                if not future_times:
                    break
                current_time = min(future_times)
                continue

            _, _, job_id, operation = heapq.heappop(ready_heap)
            self.active_flag[job_id] = False

            current_index = self.operations_pointer[job_id]

            machine_name, start_time, end_time, actual_duration = self._assign_machine(
                operation, current_time, self.job_ready_time[job_id]
            )

            op_id = operation.get("idOperation", current_index)
            op_name = operation.get("operationName")
            if not isinstance(op_name, str):
                op_name = f"J{job_id}_O{op_id}"

            schedule.append(
                {
                    "idJob": job_id,
                    "idOperation": op_id,
                    "operationName": op_name,
                    "assignedMachine": machine_name,
                    "begin_time": round(start_time, 4),
                    "end_time": round(end_time, 4),
                    "duration": round(actual_duration, 4),
                }
            )

            self.machine_availability[machine_name] = end_time
            self.job_ready_time[job_id] = end_time
            self.operations_pointer[job_id] += 1

            remaining_jobs = [
                self.job_ready_time[jid]
                for jid, idx in self.operations_pointer.items()
                if idx < len(self.operations_map[jid])
            ]
            if remaining_jobs:
                current_time = min(remaining_jobs)

        schedule.sort(key=lambda op: (op["begin_time"], op["assignedMachine"]))
        metrics = self._calculate_metrics(schedule)
        self._validate(schedule)
        return schedule, metrics

    def _activate_ready_operations(self, current_time: float, heap: List[Tuple[float, float, int, Dict]]) -> None:
        for job_id, pointer in list(self.operations_pointer.items()):
            if self.active_flag[job_id]:
                continue
            operations = self.operations_map[job_id]
            if pointer >= len(operations):
                continue
            if self.job_ready_time[job_id] > current_time:
                continue
            operation = operations[pointer]
            if not isinstance(operation, dict):
                continue
            c_machines = safe_get(operation, "cMachines")
            if not isinstance(c_machines, dict) or not c_machines:
                continue
            priority = self.strategy.priority_fn(job_id, operation, current_time)
            heapq.heappush(
                heap,
                (
                    priority,
                    self.job_ready_time[job_id],
                    job_id,
                    operation,
                ),
            )
            self.active_flag[job_id] = True

    def _assign_machine(
        self,
        operation: Dict,
        current_time: float,
        job_release: float,
    ) -> Tuple[str, float, float, float]:
        best_machine = None
        best_start = None
        best_end = math.inf
        best_duration = None

        machines = safe_get(operation, "cMachines", {})
        if not isinstance(machines, dict) or not machines:
            raise ValueError("该工序缺少可用机器。")

        for machine_name, raw_duration in machines.items():
            duration = float(raw_duration)
            start_time = max(
                current_time,
                job_release,
                self.machine_availability.get(machine_name, 0.0),
            )
            end_time = start_time + duration

            if end_time < best_end or (
                math.isclose(end_time, best_end)
                and (best_machine is None or machine_name < best_machine)
            ):
                best_machine = machine_name
                best_start = start_time
                best_end = end_time
                best_duration = duration

        if best_machine is None:
            raise ValueError("未找到可用机器。")

        return cast(str, best_machine), cast(float, best_start), cast(float, best_end), cast(float, best_duration)

    def _calculate_metrics(self, schedule: List[ScheduleEntry]) -> ScheduleMetrics:
        if not schedule:
            return ScheduleMetrics(0.0, 0, 0.0, 0.0)

        makespan = max(op["end_time"] for op in schedule)
        machine_utilization: Dict[str, float] = {}

        for machine in self.machine_names:
            work_time = sum(
                op["duration"] for op in schedule if op["assignedMachine"] == machine
            )
            utilization = 0.0 if makespan == 0 else (work_time / makespan) * 100
            machine_utilization[machine] = utilization

        utilizations = list(machine_utilization.values())
        average_utilization = statistics.fmean(utilizations) if utilizations else 0.0
        balance_factor = statistics.pstdev(utilizations) if len(utilizations) > 1 else 0.0

        return ScheduleMetrics(
            makespan=makespan,
            total_operations=len(schedule),
            average_machine_utilization=average_utilization,
            load_balance_factor=balance_factor,
        )

    def _validate(self, schedule: List[ScheduleEntry]) -> None:
        expected_total = self.total_operations
        if len(schedule) != expected_total:
            raise ValueError("生成的调度未覆盖全部工序。")

        for op in schedule:
            if not math.isclose(op["begin_time"] + op["duration"], op["end_time"], rel_tol=1e-6):
                raise ValueError("调度时间不一致。")

        machine_slots: Dict[str, List[Tuple[float, float]]] = {name: [] for name in self.machine_names}
        for op in schedule:
            machine_slots[op["assignedMachine"]].append((op["begin_time"], op["end_time"]))

        for slots in machine_slots.values():
            slots.sort()
            for i in range(1, len(slots)):
                prev_end = slots[i - 1][1]
                start = slots[i][0]
                if start < prev_end - 1e-6:
                    raise ValueError("机器时间段发生重叠。")


# =========================
# Rules
# =========================

def parse_rules(rule_names: List[str]) -> List[RuleStrategy]:
    def spt_priority(job_id: int, operation: Dict, _: float) -> float:
        machines = safe_get(operation, "cMachines", {})
        if isinstance(machines, dict) and machines:
            return min(float(v) for v in machines.values())
        return float("inf")

    def lpt_priority(job_id: int, operation: Dict, _: float) -> float:
        machines = safe_get(operation, "cMachines", {})
        if isinstance(machines, dict) and machines:
            return -min(float(v) for v in machines.values())
        return float("inf")

    def edd_priority(job_id: int, operation: Dict, _: float) -> float:
        due = safe_get(operation, "due_date")
        if due is None:
            due = safe_get(operation, "DueDate")
        if due is None:
            due = float("inf")
        try:
            due_val = float(due)
        except (TypeError, ValueError):
            due_val = float("inf")
        return due_val

    def sptl_priority(job_id: int, operation: Dict, _: float) -> float:
        machines = safe_get(operation, "cMachines", {})
        if not (isinstance(machines, dict) and machines):
            return float("inf")
        try:
            times = [float(v) for v in machines.values()]
        except (TypeError, ValueError):
            return float("inf")
        min_t = min(times)
        max_t = max(times)
        return float(min_t - 1e-6 * max_t)

    builtins: Dict[str, RulePriorityFn] = {
        "SPT": spt_priority,
        "LPT": lpt_priority,
        "EDD": edd_priority,
        "SPTL": sptl_priority,
    }

    strategies = []
    for name in rule_names:
        upper = name.upper()
        if upper not in builtins:
            raise ValueError(f"未知规则: {name}")
        strategies.append(RuleStrategy(name=upper, priority_fn=builtins[upper]))

    return strategies


# =========================
# Window extraction
# =========================

def build_operation_lookup(instance_data: Dict) -> Dict[Tuple[int, int], Dict]:
    """
    构建工序查找表:
    (job_id, op_id) -> {
        "arrival_time": float,
        "candidates": {"M0": 5, "M1": 7},
        "prev_op": (job_id, prev_op_id) or None
    }
    """
    lookup = {}
    jobs = instance_data.get("jobs", [])
    for job in jobs:
        if not isinstance(job, dict):
            continue
        job_id = job.get("idJob")
        if job_id is None:
            continue
        arrival_time = float(job.get("AT", 0))
        operations = job.get("operations", [])
        operations = sorted(
            [op for op in operations if isinstance(op, dict)],
            key=lambda x: x.get("idOperation", 0)
        )

        for idx, op in enumerate(operations):
            op_id = op.get("idOperation", idx)
            prev_op = None if idx == 0 else (job_id, operations[idx - 1].get("idOperation", idx - 1))
            lookup[(job_id, op_id)] = {
                "arrival_time": arrival_time,
                "candidates": dict(op.get("cMachines", {})),
                "prev_op": prev_op,
            }
    return lookup


def build_schedule_lookup(schedule: List[ScheduleEntry]) -> Dict[Tuple[int, int], ScheduleEntry]:
    return {(op["idJob"], op["idOperation"]): op for op in schedule}


def get_machine_release(machine_names: List[str], schedule: List[ScheduleEntry], ws: float) -> Dict[str, float]:
    """
    相对于窗口起点 ws，各机器还要多久释放
    """
    release = {m: 0.0 for m in machine_names}
    for m in machine_names:
        for op in schedule:
            if op["assignedMachine"] != m:
                continue
            if op["begin_time"] <= ws < op["end_time"]:
                release[m] = max(release[m], float(op["end_time"]) - ws)
    return release

# Window-ready: include operations that can start before we on at least one candidate machine.
def get_ready_ops(
    instance_data: Dict,
    schedule: List[ScheduleEntry],
    ws: float,
    we: float
) -> List[Dict]:
    """
    提取时间窗口 [ws, we) 内的 candidate operations。

    一个工序属于 candidate_ops_in_window(ws, we)，若满足：
    1. 它在 ws 时刻尚未开始；
    2. 它所属作业在 we 之前已到达；
    3. 若它有前序工序，则前序工序在 we 之前完成；若无前序，则天然满足；
    4. 至少存在一个候选机器 m，使得：
         max(arrival_time, prev_finish_time, machine_release_abs_time[m]) + proc_time(m) <= we
       即该工序在窗口内至少有机会被安排并完成。
    """
    op_lookup = build_operation_lookup(instance_data)
    schedule_lookup = build_schedule_lookup(schedule)

    # 先计算每台机器在 ws 时刻的绝对释放时刻
    # machine_release[m] 是相对 ws 的剩余释放时间，所以要转成绝对时刻
    machine_release = get_machine_release(
        [m.get("Mname") for m in instance_data.get("machines", []) if isinstance(m, dict) and m.get("Mname") is not None],
        schedule,
        ws
    )
    machine_release_abs = {m: ws + rel for m, rel in machine_release.items()}

    candidate_ops = []

    for (job_id, op_id), meta in op_lookup.items():
        sched = schedule_lookup.get((job_id, op_id))
        if sched is None:
            continue

        # 条件1：在 ws 时刻尚未开始
        if float(sched["begin_time"]) < ws:
            continue

        # 条件2：作业在 we 之前已到达
        arrival_time = float(meta["arrival_time"])
        if arrival_time >= we:
            continue

        # 条件3：前序工序（若有）须在 we 之前完成
        prev_op = meta["prev_op"]
        if prev_op is None:
            prev_finish_time = ws
        else:
            prev_sched = schedule_lookup.get(prev_op)
            if prev_sched is None:
                continue
            prev_finish_time = float(prev_sched["end_time"])
            if prev_finish_time >= we:
                continue

        # 条件4：至少存在一台候选机可以让它在 we 之前完成
        candidates = meta["candidates"]
        feasible_in_window = False

        # At least one machine can start this operation before window end.
        for machine_name, _proc_time in candidates.items():
            machine_ready_time = machine_release_abs.get(machine_name, ws)
            earliest_start = max(arrival_time, prev_finish_time, machine_ready_time)

            if earliest_start < we:
                feasible_in_window = True
                break

        if not feasible_in_window:
            continue

        candidate_ops.append(
            {
                "op": [job_id, op_id],
                "cand": candidates
            }
        )

    candidate_ops.sort(key=lambda x: (x["op"][0], x["op"][1]))
    return candidate_ops


def get_event_ready_ops(
    instance_data: Dict,
    schedule: List[ScheduleEntry],
    ws: float,
    we: float,
) -> List[Dict]:
    """
    Event-driven ws-ready operation set.
    At most one operation per job is included (the frontier op at ws).
    """
    schedule_lookup = build_schedule_lookup(schedule)
    _ = we

    ready_ops: List[Dict] = []
    jobs = instance_data.get("jobs", [])
    if not isinstance(jobs, list):
        return ready_ops

    for job in jobs:
        if not isinstance(job, dict):
            continue

        job_id = _to_int(job.get("idJob"), default=None)
        if job_id is None:
            continue

        arrival_time = float(job.get("AT", 0))
        if arrival_time > ws:
            continue

        operations = job.get("operations", [])
        if not isinstance(operations, list):
            continue
        operations = sorted(
            [op for op in operations if isinstance(op, dict)],
            key=lambda x: x.get("idOperation", 0),
        )
        if not operations:
            continue

        prev_finish_time = arrival_time
        frontier_op: Optional[Dict] = None

        for idx, op in enumerate(operations):
            op_id = _to_int(op.get("idOperation"), idx)
            if op_id is None:
                continue

            sched = schedule_lookup.get((job_id, op_id))
            if sched is None:
                continue

            begin_time = float(sched["begin_time"])
            end_time = float(sched["end_time"])

            if end_time <= ws:
                prev_finish_time = end_time
                continue

            # This operation is still running at ws -> no frontier op for this job now.
            if begin_time < ws:
                frontier_op = None
                break

            # First operation not started yet; ready iff predecessors are done by ws.
            if prev_finish_time <= ws :
                frontier_op = op
            break

        if frontier_op is None:
            continue

        candidates = safe_get(frontier_op, "cMachines", {})
        if not isinstance(candidates, dict) or not candidates:
            continue

        frontier_op_id = _to_int(frontier_op.get("idOperation"), 0)
        if frontier_op_id is None:
            continue

        ready_ops.append(
            {
                "op": [job_id, frontier_op_id],
                "cand": candidates,
            }
        )

    ready_ops.sort(key=lambda x: (x["op"][0], x["op"][1]))
    return ready_ops


# def get_ready_ops(instance_data: Dict, schedule: List[ScheduleEntry], ws: float) -> List[Dict]:
#     """
#     提取窗口起点 ws 时刻的 ready_ops:
#     - 工序尚未开始
#     - 作业已到达
#     - 前序工序已完成（如果存在）
#     """
#     op_lookup = build_operation_lookup(instance_data)
#     schedule_lookup = build_schedule_lookup(schedule)
#
#     ready_ops = []
#     for (job_id, op_id), meta in op_lookup.items():
#         sched = schedule_lookup.get((job_id, op_id))
#         if sched is None:
#             continue
#
#         # 该工序在 ws 前已开始，不属于当前窗口的新决策对象
#         if float(sched["begin_time"]) < ws:
#             continue
#
#         # 作业尚未到达
#         if meta["arrival_time"] > ws:
#             continue
#
#         prev_op = meta["prev_op"]
#         if prev_op is not None:
#             prev_sched = schedule_lookup.get(prev_op)
#             if prev_sched is None:
#                 continue
#             if float(prev_sched["end_time"]) > ws:
#                 continue
#
#         ready_ops.append({
#             "op": [job_id, op_id],
#             "cand": meta["candidates"]
#         })
#
#     ready_ops.sort(key=lambda x: (x["op"][0], x["op"][1]))
#     return ready_ops


# def extract_window_schedule(
#     machine_names: List[str],
#     schedule: List[ScheduleEntry],
#     ready_ops: List[Dict],
#     ws: float,
#     we: float
# ) -> Dict:
#     """
#     提取窗口 [ws, we) 内的局部调度输出
#     输出格式只保留 schedule
#     """
#     ready_set = {tuple(item["op"]) for item in ready_ops}
#     machine_sequences = {m: [] for m in machine_names}
#
#     window_ops = []
#     for op in schedule:
#         op_key = (op["idJob"], op["idOperation"])
#         if op_key not in ready_set:
#             continue
#         if ws <= float(op["begin_time"]) < we:
#             window_ops.append(op)
#
#     grouped = {m: [] for m in machine_names}
#     for op in window_ops:
#         grouped[op["assignedMachine"]].append(op)
#
#     for m in machine_names:
#         grouped[m].sort(key=lambda x: (x["begin_time"], x["idJob"], x["idOperation"]))
#         machine_sequences[m] = [[op["idJob"], op["idOperation"]] for op in grouped[m]]
#
#     return {"schedule": machine_sequences}

def extract_window_schedule(
    machine_names: List[str],
    schedule: List[ScheduleEntry],
    ready_ops: List[Dict],
    ws: float,
    we: float
) -> Dict:
    """
    提取窗口 [ws, we) 内的局部调度输出
    输出格式只保留 schedule
    不再用 ready_ops 过滤
    """
    machine_sequences = {m: [] for m in machine_names}
    ready_set = {tuple(item["op"]) for item in ready_ops}

    window_ops = []
    for op in schedule:
        op_key = (op["idJob"], op["idOperation"])
        if op_key not in ready_set:
            continue
        if ws <= float(op["begin_time"]) < we:
            window_ops.append(op)

    grouped = {m: [] for m in machine_names}
    for op in window_ops:
        machine_name = op["assignedMachine"]
        if machine_name not in grouped:
            grouped[machine_name] = []
        grouped[machine_name].append(op)

    for m in machine_names:
        grouped[m].sort(key=lambda x: (x["begin_time"], x["idJob"], x["idOperation"]))
        machine_sequences[m] = [[op["idJob"], op["idOperation"]] for op in grouped[m]]

    return {"schedule": machine_sequences}

def build_window_samples(instance_data: Dict, full_schedule: List[ScheduleEntry], window_size: float) -> List[Dict[str, str]]:
    """
    将完整调度方案切成多个时间窗口的 SFT 样本
    """
    machine_names = [
        m.get("Mname") for m in instance_data.get("machines", [])
        if isinstance(m, dict) and m.get("Mname") is not None
    ]

    if not machine_names or not full_schedule:
        return []

    makespan = max(float(op["end_time"]) for op in full_schedule)
    samples = []

    ws = 0.0
    while ws < makespan:
        if ws+window_size > makespan:
            we = makespan
        else:
            we = ws + window_size

        machine_release = get_machine_release(machine_names, full_schedule, ws)
        ready_ops = get_ready_ops(instance_data, full_schedule, ws, we)
        response_obj = extract_window_schedule(machine_names, full_schedule, ready_ops, ws, we)

        has_schedule = any(len(v) > 0 for v in response_obj["schedule"].values())

        # 如果既没有ready_ops，也没有安排的序列，则跳过该窗口
        # Filter out samples whose response has no scheduled operations.
        if not has_schedule:
            ws = we
            continue

        prompt_instance = {
            "ws": round(ws, 4),
            "we": round(we, 4),
            "machine_release": {k: round(v, 4) for k, v in machine_release.items()},
            "ready_ops": ready_ops
        }

        prompt = format_scheduler_prompt(prompt_instance)
        response = json.dumps(response_obj, ensure_ascii=False, separators=(",", ":"))

        samples.append({
            "prompt": prompt,
            "response": response
        })

        ws = we

    return samples


def get_disturbance_event_times(instance_data: Dict, makespan: float) -> List[float]:
    """
    Placeholder for future disturbance-driven chunking.
    Return absolute event times in (0, makespan).
    """
    _ = instance_data
    _ = makespan
    return []


def get_arrival_event_times(instance_data: Dict, makespan: float) -> List[float]:
    event_times: List[float] = []
    jobs = instance_data.get("jobs", [])
    if not isinstance(jobs, list):
        return event_times

    for job in jobs:
        if not isinstance(job, dict):
            continue
        t = float(job.get("AT", 0))
        if 0.0 < t < makespan:
            event_times.append(t)
    return event_times


def build_completion_event_windows(
    full_schedule: List[ScheduleEntry],
    arrival_events: List[float],
    disturbance_events: List[float],
) -> List[Tuple[float, float]]:
    if not full_schedule:
        return []

    makespan = max(float(op["end_time"]) for op in full_schedule)
    if makespan <= 0:
        return []

    event_points = {0.0, makespan}
    event_points.update(float(op["end_time"]) for op in full_schedule)
    event_points.update(arrival_events)

    for event_time in disturbance_events:
        try:
            t = float(event_time)
        except (TypeError, ValueError):
            continue
        if 0.0 < t < makespan:
            event_points.add(t)

    sorted_points = sorted(event_points)
    windows: List[Tuple[float, float]] = []
    for idx in range(len(sorted_points) - 1):
        ws = sorted_points[idx]
        we = sorted_points[idx + 1]
        if we > ws:
            windows.append((ws, we))
    return windows


def build_completion_event_samples(instance_data: Dict, full_schedule: List[ScheduleEntry]) -> List[Dict[str, str]]:
    """
    Chunk schedule using completion events (and future disturbance events).
    Each sample corresponds to an event window [ws, we).
    """
    machine_names = [
        m.get("Mname") for m in instance_data.get("machines", [])
        if isinstance(m, dict) and m.get("Mname") is not None
    ]

    if not machine_names or not full_schedule:
        return []

    makespan = max(float(op["end_time"]) for op in full_schedule)
    arrival_events = get_arrival_event_times(instance_data, makespan)
    disturbance_events = get_disturbance_event_times(instance_data, makespan)
    event_windows = build_completion_event_windows(full_schedule, arrival_events, disturbance_events)

    samples: List[Dict[str, str]] = []
    for ws, we in event_windows:
        machine_release = get_machine_release(machine_names, full_schedule, ws)
        ready_ops = get_event_ready_ops(instance_data, full_schedule, ws, we)
        response_obj = extract_window_schedule(machine_names, full_schedule, ready_ops, ws, we)

        has_schedule = any(len(v) > 0 for v in response_obj["schedule"].values())
        # Filter out samples whose response has no scheduled operations.
        if not has_schedule:
            continue

        prompt_instance = {
            "ws": round(ws, 4),
            "we": round(we, 4),
            "machine_release": {k: round(v, 4) for k, v in machine_release.items()},
            "ready_ops": ready_ops,
        }

        prompt = format_scheduler_prompt(prompt_instance)
        response = json.dumps(response_obj, ensure_ascii=False, separators=(",", ":"))
        samples.append({"prompt": prompt, "response": response})

    return samples


# =========================
# IO
# =========================

def collect_instances(instances_dir: Path, limit: Optional[int]) -> List[Path]:
    files = sorted(instances_dir.rglob("*.json"))
    if limit:
        files = files[:limit]
    return files


# =========================
# Main
# =========================

def main():
    parser = argparse.ArgumentParser(description="使用规则生成 Scheduler-Generator 的窗口级 SFT 样本")
    parser.add_argument(
        "--instances-dir",
        type=str,
        default=str(DATA_DIR),
        help="包含调度实例的目录",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=str(Path(__file__).parent / "scheduler_sft_window_dataset.jsonl"),
        help="保存生成样本的 JSONL 路径",
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=152,
        help="限制处理的实例数量",
    )
    parser.add_argument(
        "--min-operations",
        type=int,
        default=1,
        help="过滤掉工序总数低于该阈值的实例",
    )
    parser.add_argument(
        "--rules",
        type=str,
        default="SPT,LPT,EDD",
        help="使用的调度规则（支持：SPT,LPT,EDD,SPTL）",
    )
    parser.add_argument(
        "--window-size",
        type=float,
        default=10.0,
        help="时间窗口长度",
    )
    parser.add_argument(
        "--chunk-mode",
        type=str,
        default="completion_event",
        choices=["completion_event", "time"],
        help="chunk mode: completion_event or time",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args()
    if args.chunk_mode == "time" and args.window_size <= 0:
        raise ValueError("--window-size must be > 0 when --chunk-mode=time")

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    instances_dir = Path(args.instances_dir).resolve()
    output_path = Path(args.output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rule_names = [r.strip() for r in args.rules.split(",") if r.strip()]
    strategies = parse_rules(rule_names)
    logger.info("chunk mode: %s", args.chunk_mode)
    logger.info("启用规则: %s", ", ".join(strategy.name for strategy in strategies))

    instance_files = collect_instances(instances_dir, args.max_instances)
    logger.info("找到 %d 个候选实例。", len(instance_files))

    total_tasks = len(instance_files) * len(strategies)
    written = 0

    with output_path.open("w", encoding="utf-8") as writer, tqdm(total=total_tasks, desc="生成窗口级SFT数据") as pbar:
        for file_path in instance_files:
            try:
                with file_path.open("r", encoding="utf-8") as f:
                    instance_data = json.load(f)
            except Exception as exc:
                logger.warning("读取实例 %s 失败: %s", file_path, exc)
                pbar.update(len(strategies))
                continue

            if not isinstance(instance_data, dict):
                logger.warning("实例 %s 的格式不是字典结构，跳过。", file_path.name)
                pbar.update(len(strategies))
                continue

            try:
                instance_data = canonicalize_instance(instance_data)
            except Exception as exc:
                logger.warning("实例 %s 规范化失败: %s", file_path.name, exc)
                pbar.update(len(strategies))
                continue

            jobs = instance_data.get("jobs", [])
            if not isinstance(jobs, list) or not jobs:
                logger.debug("实例 %s 规范化后无有效作业，跳过。", file_path.name)
                pbar.update(len(strategies))
                continue

            total_ops = sum(len(job.get("operations", [])) for job in jobs if isinstance(job, dict))
            if total_ops < args.min_operations:
                logger.debug("实例 %s 工序数量不足，跳过。", file_path.name)
                pbar.update(len(strategies))
                continue

            for strategy in strategies:
                try:
                    scheduler = RuleBasedScheduler(instance_data, strategy)
                    schedule, metrics = scheduler.generate()
                    if not schedule:
                        logger.debug("规则 %s 在实例 %s 上未生成有效调度，跳过。", strategy.name, file_path.name)
                        continue

                    if args.chunk_mode == "completion_event":
                        window_samples = build_completion_event_samples(
                            instance_data=instance_data,
                            full_schedule=schedule,
                        )
                    else:
                        window_samples = build_window_samples(
                            instance_data=instance_data,
                            full_schedule=schedule,
                            window_size=args.window_size,
                        )

                    for sample in window_samples:
                        writer.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        written += 1

                except Exception as exc:
                    logger.warning("规则 %s 处理实例 %s 失败: %s", strategy.name, file_path.name, exc)
                finally:
                    pbar.update(1)

    logger.info("已成功写入 %d 条窗口级 SFT 样本至 %s", written, output_path)


if __name__ == "__main__":
    main()
