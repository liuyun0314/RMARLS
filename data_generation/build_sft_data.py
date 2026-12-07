"""
SFT 数据集生成脚本
用于构建监督微调（SFT）训练数据

使用方法：
    python build_sft_dataset.py --input instances.json --output sft_data.jsonl --num-samples 100
"""

import json
import argparse
import random
import sys
import heapq
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent))
from config import DATA_DIR

from schemas import SFTDataRecord, AgentRole, Difficulty, DataSource, validate_jsonl_file
from agent_templates import get_agent_config, EXAMPLE_OUTPUT_SCHEDULER, EXAMPLE_OUTPUT_ANALYZER, EXAMPLE_OUTPUT_RESCHEDULER


class SFTDatasetBuilder:
    """SFT 数据集构建器"""

    def __init__(self, seed: int = 42):
        self.seed = seed
        random.seed(seed)
        self.counter = {"scheduler": 0, "analyzer": 0, "rescheduler": 0}

    def generate_id(self, role: AgentRole) -> str:
        """生成唯一ID"""
        self.counter[role.value] += 1
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        return f"sft_{role.value}_{timestamp}_{self.counter[role.value]:04d}"

    def build_scheduler_sample(
        self,
        jobs: List[Dict],
        machines: List[Dict],
        output: Optional[Dict] = None,
        difficulty: str = "medium",
        source: str = "simulator"
    ) -> SFTDataRecord:
        """构建 Scheduler 样本"""
        config = get_agent_config(AgentRole.SCHEDULER)

        input_instance = {
            "jobs": jobs,
            "machines": machines,
            "constraints": {
                "precedence": "同一job中前驱工序的结束时间必须小于等于后继工序的开始时间，例如，idJob相同的operations中相邻的两个operation，idoperation小的operation的结束时间必须严格小于等于idoperation大的operation的开始时间。",
                "machine_eligibility": "每道工序只能由其候选机器之一加工。",
                "machine_exclusivity": "每台机器同一时刻只能加工一道工序，时间不可重叠。"
            }
        }

        # 如果没有提供输出，使用示例输出
        if output is None:
            output = self._generate_scheduler_output(jobs, machines)

        record = SFTDataRecord(
            id=self.generate_id(AgentRole.SCHEDULER),
            role=AgentRole.SCHEDULER.value,
            system_prefix=config["system_prefix"],
            instruction=config["instruction"],
            input_instance=input_instance,
            format_spec=config["format_spec"],
            output=json.dumps(output, ensure_ascii=False),
            source=source,
            difficulty=difficulty,
            tags=["dfjsp", "initial-schedule", "makespan-optimization"],
            seed=self.seed
        )

        return record

    def build_analyzer_sample(
        self,
        current_schedule: List[Dict],
        disruption_event: Dict,
        jobs: List[Dict],
        machines: List[Dict],
        output: Optional[Dict] = None,
        difficulty: str = "medium",
        source: str = "simulator"
    ) -> SFTDataRecord:
        """构建 Analyzer 样本"""
        config = get_agent_config(AgentRole.ANALYZER)

        input_instance = {
            "current_schedule": current_schedule,
            "disruption_event": disruption_event,
            # "jobs": jobs,
            # "machines": machines
        }

        # 如果没有提供输出，使用示例输出
        if output is None:
            output = self._generate_analyzer_output(current_schedule, disruption_event)

        record = SFTDataRecord(
            id=self.generate_id(AgentRole.ANALYZER),
            role=AgentRole.ANALYZER.value,
            system_prefix=config["system_prefix"],
            instruction=config["instruction"],
            input_instance=input_instance,
            format_spec=config["format_spec"],
            output=json.dumps(output, ensure_ascii=False),
            source=source,
            difficulty=difficulty,
            tags=["dfjsp", "disruption-analysis", disruption_event.get("type", "unknown")],
            seed=self.seed
        )

        return record

    def build_rescheduler_sample(
        self,
        stable_schedule_part: List[Dict],
        impacted_operations: List[Dict],
        jobs: List[Dict],
        machines: List[Dict],
        current_time: float,
        output: Optional[Dict] = None,
        difficulty: str = "medium",
        source: str = "simulator"
    ) -> SFTDataRecord:
        """构建 Rescheduler 样本"""
        config = get_agent_config(AgentRole.RESCHEDULER)

        input_instance = {
            "stable_schedule_part": stable_schedule_part,
            "impacted_operations": impacted_operations,
            "jobs": jobs,
            "machines": machines,
            "current_time": current_time
        }

        # 如果没有提供输出，使用示例输出
        if output is None:
            output = self._generate_rescheduler_output(
                stable_schedule_part,
                impacted_operations,
                current_time,
                jobs,
                machines,
            )

        record = SFTDataRecord(
            id=self.generate_id(AgentRole.RESCHEDULER),
            role=AgentRole.RESCHEDULER.value,
            system_prefix=config["system_prefix"],
            instruction=config["instruction"],
            input_instance=input_instance,
            format_spec=config["format_spec"],
            output=json.dumps(output, ensure_ascii=False),
            source=source,
            difficulty=difficulty,
            tags=["dfjsp", "rescheduling", "local-repair"],
            seed=self.seed
        )

        return record

    def _generate_scheduler_output(self, jobs: List[Dict], machines: List[Dict]) -> Dict:

        machine_states: Dict[str, float] = {}
        for m in machines or []:
            name = m.get("Mname")
            if isinstance(name, str) and name:
                machine_states[name] = 0.0

        ops_map: Dict[int, List[Dict]] = {}
        job_ptr: Dict[int, int] = {}
        job_ready: Dict[int, float] = {}
        total_ops = 0

        for job in jobs or []:
            try:
                jid = int(job.get("idJob"))
            except Exception:
                continue

            raw_ops = job.get("operations", [])
            if not isinstance(raw_ops, list) or not raw_ops:
                continue

            valid_ops = []
            for idx, op in enumerate(raw_ops):
                cm = op.get("cMachines")
                if not isinstance(cm, dict) or not cm:
                    continue
                clean_cm = {}
                for mname, dur in cm.items():
                    try:
                        clean_cm[str(mname)] = float(dur)
                    except Exception:
                        continue
                if not clean_cm:
                    continue
                valid_ops.append({
                    "idOperation": int(op.get("idOperation", idx)),
                    "operationName": op.get("operationName", f"J{jid}_O{idx}"),
                    "cMachines": clean_cm
                })

            if not valid_ops:
                continue

            valid_ops.sort(key=lambda x: x["idOperation"])
            ops_map[jid] = valid_ops
            job_ptr[jid] = 0
            job_ready[jid] = float(job.get("AT", 0))
            total_ops += len(valid_ops)

        if total_ops == 0:
            return {"schedule": [], "makespan": 0}

        current_time = min(job_ready.values()) if job_ready else 0.0
        running: List[Tuple[float, str, int]] = []
        schedule_records: List[Dict] = []

        def complete_finished(now: float):
            while running and running[0][0] <= now:
                end_time, machine, jid = heapq.heappop(running)
                machine_states[machine] = end_time
                job_ready[jid] = end_time
                job_ptr[jid] += 1

        while any(job_ptr[jid] < len(ops_map[jid]) for jid in ops_map):
            complete_finished(current_time)

            idle_machines = [m for m, t in machine_states.items() if t <= current_time]
            ready_jobs = [
                jid for jid in ops_map
                if job_ptr[jid] < len(ops_map[jid])
                and job_ready.get(jid, float("inf")) <= current_time
            ]

            candidates: List[Tuple[float, str, int, Dict]] = []
            for machine in idle_machines:
                for jid in ready_jobs:
                    op = ops_map[jid][job_ptr[jid]]
                    duration = op["cMachines"].get(machine)
                    if duration is not None:
                        candidates.append((duration, machine, jid, op))

            if candidates:
                duration, machine, jid, op = min(
                    candidates,
                    key=lambda x: (x[0], x[2], x[3]["idOperation"], x[1])
                )
                start = current_time
                end = start + duration

                schedule_records.append({
                    "job_id": jid,
                    "operation_id": op["idOperation"],
                    "machine_id": machine,
                    "start_time": round(start, 4),
                    "end_time": round(end, 4),
                })

                machine_states[machine] = end
                job_ready[jid] = float("inf")
                heapq.heappush(running, (end, machine, jid))
            else:
                next_times = []
                if running:
                    next_times.append(running[0][0])
                future_jobs = [
                    job_ready[jid]
                    for jid in ops_map
                    if job_ptr[jid] < len(ops_map[jid])
                    and job_ready.get(jid, float("inf")) > current_time
                ]
                next_times.extend(future_jobs)
                if not next_times:
                    break
                current_time = max(current_time, min(next_times))

        makespan = max((record["end_time"] for record in schedule_records), default=0)
        return {"schedule": schedule_records, "makespan": makespan}

    def _generate_analyzer_output(
        self, current_schedule: List[Dict], disruption_event: Dict
    ) -> Dict:
        """生成 Analyzer 输出（基于规则的分析）"""
        impacted_operations = []

        event_type = disruption_event.get("type")
        event_time = disruption_event.get("time", 0)

        if event_type == "machine_failure":
            # 机器故障场景
            affected_machine = disruption_event.get("machine_id")
            for op in current_schedule:
                # 如果操作在受影响机器上且在事件时间之后
                if op.get("machine_id") == affected_machine and op.get("start_time", 0) >= event_time:
                    impacted_operations.append({
                        "job_id": op["job_id"],
                        "operation_id": op["operation_id"],
                        "reason": f"机器 {affected_machine} 发生故障",
                        "impact_type": "blocked"
                    })

        elif event_type == "new_job_arrival":
            # 新工作到达场景
            new_job = disruption_event.get("new_job", {})
            # 所有在事件时间之后的操作可能受影响（需要重新调度）
            for op in current_schedule:
                if op.get("start_time", 0) >= event_time:
                    impacted_operations.append({
                        "job_id": op["job_id"],
                        "operation_id": op["operation_id"],
                        "reason": f"新作业 {new_job.get('jobName', 'Unknown')} 在时间 {event_time} 到达，需要重新调度",
                        "impact_type": "delayed"
                    })

        return {
            "impacted_operations": impacted_operations
        }

    def _generate_rescheduler_output(
        self,
        stable_schedule_part: List[Dict],
        impacted_operations: List[Dict],
        current_time: float,
        jobs: List[Dict],
        machines: List[Dict],
    ) -> Dict:
        """使用全局 SPT 规则对受影响操作进行重排，保持作业工序顺序"""

        def parse_int(val: Any) -> Optional[int]:
            if isinstance(val, int):
                return val
            if isinstance(val, float):
                return int(val)
            if isinstance(val, str):
                digits = "".join(ch for ch in val if ch.isdigit())
                if digits:
                    try:
                        return int(digits)
                    except Exception:
                        return None
            return None

        eps = 1e-9
        schedule = list(stable_schedule_part or [])

        base_start = max(
            [float(op.get("end_time", current_time)) for op in (stable_schedule_part or [])],
            default=float(current_time),
        )
        base_start = max(base_start, float(current_time))

        machine_states: Dict[str, float] = {}
        for m in machines or []:
            name = m.get("Mname")
            if isinstance(name, str) and name:
                machine_states[name] = base_start
        for op in stable_schedule_part or []:
            machine = op.get("machine_id")
            end_time = float(op.get("end_time", base_start))
            if isinstance(machine, str) and machine:
                machine_states[machine] = max(machine_states.get(machine, base_start), end_time)

        job_catalog: Dict[int, Dict[str, Any]] = {}
        for job in jobs or []:
            jid = parse_int(job.get("idJob"))
            if jid is None:
                continue
            job_entry = {
                "job_name": job.get("jobName") or f"J{jid}",
                "AT": float(job.get("AT", 0.0)),
                "ops": {},
            }
            for op in job.get("operations", []):
                oid = parse_int(op.get("idOperation"))
                if oid is None:
                    continue
                cm_raw = op.get("cMachines", {})
                if not isinstance(cm_raw, dict) or not cm_raw:
                    continue
                cm_clean = {}
                for mname, dur in cm_raw.items():
                    try:
                        cm_clean[str(mname)] = float(dur)
                    except Exception:
                        continue
                if not cm_clean:
                    continue
                job_entry["ops"][oid] = {
                    "operation_name": op.get("operationName") or f"J{jid}O{oid}",
                    "cMachines": cm_clean,
                }
            if job_entry["ops"]:
                job_catalog[jid] = job_entry

        impacted_by_job: Dict[int, List[Dict[str, Any]]] = {}
        for impacted in impacted_operations or []:
            jid = parse_int(impacted.get("job_id"))
            oid = parse_int(impacted.get("operation_id"))
            if jid is None or oid is None:
                continue
            job_entry = job_catalog.get(jid)
            if not job_entry:
                continue
            op_entry = job_entry["ops"].get(oid)
            if not op_entry:
                continue
            impacted_by_job.setdefault(jid, []).append({
                "oid": oid,
                "job_label": impacted.get("job_id") or job_entry["job_name"] or f"J{jid}",
                "operation_label": impacted.get("operation_id") or op_entry["operation_name"] or f"O{oid}",
                "operation_name": op_entry["operation_name"],
                "cMachines": op_entry["cMachines"],
            })

        if not impacted_by_job:
            makespan = max([float(op.get("end_time", base_start)) for op in schedule], default=base_start)
            return {"schedule": schedule, "makespan": makespan}

        for ops in impacted_by_job.values():
            for op in ops:
                for mname in op["cMachines"].keys():
                    machine_states.setdefault(mname, base_start)

        job_ready: Dict[int, float] = {}
        for jid, entry in job_catalog.items():
            job_ready[jid] = max(base_start, float(entry.get("AT", base_start)))
        for op in stable_schedule_part or []:
            jid = parse_int(op.get("job_id"))
            if jid is None:
                continue
            end_time = float(op.get("end_time", base_start))
            job_ready[jid] = max(job_ready.get(jid, base_start), end_time)

        job_states: Dict[int, Dict[str, Any]] = {}
        total_ops = 0
        for jid, ops_list in impacted_by_job.items():
            clean_ops = []
            for item in sorted(ops_list, key=lambda x: x["oid"]):
                if not item["cMachines"]:
                    continue
                clean_ops.append({
                    "oid": item["oid"],
                    "job_label": item["job_label"],
                    "operation_label": item["operation_label"],
                    "operation_name": item["operation_name"],
                    "cMachines": item["cMachines"],
                })
            if not clean_ops:
                continue
            total_ops += len(clean_ops)
            job_states[jid] = {
                "id": jid,
                "job_label": clean_ops[0]["job_label"],
                "available_time": job_ready.get(jid, base_start),
                "next_idx": 0,
                "ops": clean_ops,
            }

        if total_ops == 0:
            makespan = max([float(op.get("end_time", base_start)) for op in schedule], default=base_start)
            return {"schedule": schedule, "makespan": makespan}

        time_cursor = base_start
        scheduled_ops = 0

        while scheduled_ops < total_ops:
            assigned_in_cycle = False
            while True:
                idle_machines = [m for m, busy_until in machine_states.items() if busy_until <= time_cursor + eps]
                ready_jobs = [
                    job
                    for job in job_states.values()
                    if job["next_idx"] < len(job["ops"]) and job["available_time"] <= time_cursor + eps
                ]

                if not idle_machines or not ready_jobs:
                    break

                best_choice: Optional[Dict[str, Any]] = None
                for job in ready_jobs:
                    current_op = job["ops"][job["next_idx"]]
                    for machine in idle_machines:
                        duration = current_op["cMachines"].get(machine)
                        if duration is None:
                            continue
                        if (
                            best_choice is None
                            or duration < best_choice["duration"] - eps
                            or (
                                abs(duration - best_choice["duration"]) <= eps
                                and (job["id"], machine) < (best_choice["job_id"], best_choice["machine"])
                            )
                        ):
                            best_choice = {
                                "job_id": job["id"],
                                "job": job,
                                "op": current_op,
                                "machine": machine,
                                "duration": duration,
                            }

                if best_choice is None:
                    break

                start = time_cursor
                finish = time_cursor + best_choice["duration"]
                job = best_choice["job"]
                machine = best_choice["machine"]
                op = best_choice["op"]

                machine_states[machine] = finish
                job["available_time"] = finish
                job["next_idx"] += 1
                scheduled_ops += 1
                assigned_in_cycle = True

                schedule.append({
                    "job_id": op["job_label"],
                    "operation_id": op["operation_label"],
                    "machine_id": machine,
                    "start_time": round(start, 4),
                    "end_time": round(finish, 4),
                })

            if scheduled_ops >= total_ops:
                break

            if assigned_in_cycle:
                continue

            next_times = []
            for busy_until in machine_states.values():
                if busy_until > time_cursor + eps:
                    next_times.append(busy_until)
            for job in job_states.values():
                if job["next_idx"] < len(job["ops"]) and job["available_time"] > time_cursor + eps:
                    next_times.append(job["available_time"])

            if not next_times:
                break

            time_cursor = max(time_cursor, min(next_times))

        makespan = max([float(op.get("end_time", base_start)) for op in schedule], default=base_start)
        return {"schedule": schedule, "makespan": makespan}

    def build_from_instances(
        self, instances: List[Dict], role_distribution: Optional[Dict[str, float]] = None
    ) -> List[SFTDataRecord]:
        """
        从实例列表批量构建数据

        针对每个实例生成所有三种角色的��据:
        - 1个 Scheduler 样本: 直接生成初始调度方案
        - 2个 Analyzer 样本: 新作业到达 + 机器损坏
        - 2个 Rescheduler 样本: 针对上述2个分析场景生成重调度方案

        因此,300个实例将生成: 300个scheduler + 600个analyzer + 600个rescheduler = 1500个样本
        """
        records = []

        for idx, instance in enumerate(instances[:336]):
            jobs = instance.get("jobs", [])
            machines = instance.get("machines", [])
            difficulty = instance.get("difficulty", "medium")
            source = instance.get("source", "simulator")

            # 调试信息：检查数据
            if not machines:
                print(f"⚠️ 警告: 实例 {idx} 的 machines 为空!")
                print(f"实例的keys: {list(instance.keys())}")
                print(f"实例内容: {json.dumps(instance, ensure_ascii=False, indent=2)[:500]}...")
                continue  # 跳过这个有问题的实例

            # 1. 生成 Scheduler 样本 (初始调度方案)
            scheduler_record = self.build_scheduler_sample(
                jobs=jobs,
                machines=machines,
                difficulty=difficulty,
                source=source
            )
            records.append(scheduler_record)

            # 获取调度方案用于后续分析
            initial_schedule = self._generate_scheduler_output(jobs, machines)["schedule"]

            # 2. 生成 Analyzer 样本 (新作业到达 + 机器损坏)
            analyzer_samples = []

            # 2.1 新作业到达场景
            new_job_time = random.randint(10, max(30, len(initial_schedule) * 5))
            new_job_id = self._get_next_job_id(jobs)
            num_cMachines = 1
            if len(machines) > 1:
                num_cMachines = random.randint(1, len(machines))
            else:
                num_cMachines = 1
            new_job_disruption = {
                "type": "new_job_arrival",
                "time": new_job_time,
                "new_job": {
                    "idJob": new_job_id,
                    "jobName": f"J{new_job_id}",
                    "operations": [
                        {
                            "idJob": new_job_id,
                            "idOperation": k,
                            "operationName": f"J{new_job_id}O{k}",
                            "cMachines": {
                                machine["Mname"]: random.randint(1, 99)
                                for machine in random.sample(machines, num_cMachines)
                            }
                        }
                        for k in range(random.randint(2, min(5, len(jobs[0].get("operations", [])) if jobs else 3)))
                    ],
                    "AT": new_job_time,
                    "due_date": new_job_time + random.randint(50, 100),
                    "weight": random.uniform(0.5, 2.0)
                }
            }

            analyzer_new_job = self.build_analyzer_sample(
                current_schedule=initial_schedule,
                disruption_event=new_job_disruption,
                jobs=jobs,
                machines=machines,
                difficulty=difficulty,
                source=source
            )
            records.append(analyzer_new_job)
            analyzer_samples.append((analyzer_new_job, new_job_disruption))

            # 2.2 机器损坏场景
            if machines:
                affected_machine = random.choice(machines)["Mname"]
                machine_failure_time = random.randint(10, max(30, len(initial_schedule) * 5))
                machine_failure_disruption = {
                    "type": "machine_failure",
                    "machine_id": affected_machine,
                    "time": machine_failure_time,
                    "duration": random.randint(10, 30),
                    "description": f"机器 {affected_machine} 发生故障"
                }

                analyzer_machine_failure = self.build_analyzer_sample(
                    current_schedule=initial_schedule,
                    disruption_event=machine_failure_disruption,
                    jobs=jobs,
                    machines=machines,
                    difficulty=difficulty,
                    source=source
                )
                records.append(analyzer_machine_failure)
                analyzer_samples.append((analyzer_machine_failure, machine_failure_disruption))

            # 3. 生成 Rescheduler 样本 (针对每个分析场景)
            for analyzer_record, disruption_event in analyzer_samples:
                # 解析 analyzer 的输出获取 impacted_operations
                analyzer_output = json.loads(analyzer_record.output)
                impacted_operations = analyzer_output.get("impacted_operations", [])

                # 从初始调度中计算稳定部分：排除受影响的操作
                impacted_op_keys = {(op["job_id"], op["operation_id"]) for op in impacted_operations}
                stable_schedule_part = [
                    op for op in initial_schedule
                    if (op["job_id"], op["operation_id"]) not in impacted_op_keys
                ]

                rescheduler_record = self.build_rescheduler_sample(
                    stable_schedule_part=stable_schedule_part,
                    impacted_operations=impacted_operations,
                    jobs=jobs,
                    machines=machines,
                    current_time=disruption_event.get("time", 0),
                    difficulty=difficulty,
                    source=source
                )
                records.append(rescheduler_record)

        return records

    def _get_next_job_id(self, jobs: List[Dict]) -> int:
        """获取下一个作业ID"""
        max_id = 0
        for job in jobs:
            job_id = job.get("idJob")
            if isinstance(job_id, (int, float)):
                max_id = max(max_id, int(job_id))
            elif isinstance(job_id, str):
                import re
                match = re.search(r"(\d+)", job_id)
                if match:
                    max_id = max(max_id, int(match.group(1)))
        return max_id + 1

    def save_to_jsonl(self, records: List[SFTDataRecord], output_path: str):
        """保存到 JSONL 文件"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        saved_count = 0
        failed_records = []

        with open(output_file, 'w', encoding='utf-8') as f:
            for i, record in enumerate(records):
                try:
                    json_str = record.to_json()
                    # 再次验证生成的JSON是否完整（双重保险）
                    json.loads(json_str)
                    f.write(json_str + '\n')
                    saved_count += 1
                except Exception as e:
                    failed_records.append((i + 1, record.id, str(e)))
                    print(f"⚠️ 警告: 第 {i+1} 条记录序列化失败: {str(e)[:100]}")
                    print(f"   记录ID: {record.id}, 角色: {record.role}")
                    continue

        print(f"✓ 已保存 {saved_count}/{len(records)} 条 SFT 数据到: {output_path}")

        if failed_records:
            print(f"\n✗ 失败记录统计:")
            print(f"   总计失败: {len(failed_records)} 条")
            for idx, record_id, error in failed_records[:5]:
                print(f"   - 记录 #{idx} (ID: {record_id}): {error[:80]}...")

        # 验证文件
        is_valid, errors = validate_jsonl_file(str(output_file), "sft")
        if is_valid:
            print(f"✓ 数据验证通过")
        else:
            print(f"✗ 数据验证失败:")
            for error in errors[:5]:  # 只显示前5个错误
                print(f"  - {error}")


def main():
    parser = argparse.ArgumentParser(description="构建 SFT 训练数据集")
    parser.add_argument(
        "--input",
        type=str,
        default=str(DATA_DIR),
        help="输入实例文件路径（JSON格式）"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).parent / "sft_data2.jsonl"),
        help="输出 JSONL 文件路径"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="生成样本数量（如果不提供输入文件）"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )
    parser.add_argument(
        "--demo",
        type=bool,
        default=False,
        help="生成演示样本"
    )

    args = parser.parse_args()

    builder = SFTDatasetBuilder(seed=args.seed)

    if args.demo:
        print("=== 生成演示样本 ===\n")
        records = generate_demo_samples(builder)
    elif args.input:
        input_path = Path(args.input)

        # 判断是目录还是文件
        if input_path.is_dir():
            print(f"=== 从目录递归加载实例: {args.input} ===\n")
            # 递归搜索所有 JSON 文件
            json_files = sorted(input_path.rglob("*.json"))
            print(f"找到 {len(json_files)} 个 JSON 文件\n")

            instances = []
            for json_file in json_files:
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        instance_data = json.load(f)
                        if isinstance(instance_data, dict):
                            instances.append(instance_data)
                        elif isinstance(instance_data, list):
                            instances.extend(instance_data)
                except Exception as e:
                    print(f"⚠️  跳过文件 {json_file.name}: {str(e)}")
                    continue

            print(f"成功加载 {len(instances)} 个实例\n")
            records = builder.build_from_instances(instances)
        else:
            print(f"=== 从文件加载实例: {args.input} ===\n")
            with open(input_path, 'r', encoding='utf-8') as f:
                instances = json.load(f)
                if not isinstance(instances, list):
                    instances = [instances]
            records = builder.build_from_instances(instances)
    else:
        print(f"=== 生成 {args.num_samples} 个合成样本 ===\n")
        records = generate_synthetic_samples(builder, args.num_samples)

    builder.save_to_jsonl(records, args.output)

    # 统计信息
    role_counts = {}
    for record in records:
        role_counts[record.role] = role_counts.get(record.role, 0) + 1

    print(f"\n统计信息:")
    print(f"  总样本数: {len(records)}")
    for role, count in role_counts.items():
        print(f"  {role}: {count}")


def generate_demo_samples(builder: SFTDatasetBuilder) -> List[SFTDataRecord]:
    """生成演示样本"""
    records = []

    # Scheduler 样本
    demo_jobs = [
        {
            "id": "J1",
            "operations": [
                {"id": "O1_1", "duration": 10, "eligible_machines": ["M1", "M2"]},
                {"id": "O1_2", "duration": 15, "eligible_machines": ["M2", "M3"]}
            ]
        },
        {
            "id": "J2",
            "operations": [
                {"id": "O2_1", "duration": 12, "eligible_machines": ["M1"]},
                {"id": "O2_2", "duration": 8, "eligible_machines": ["M3"]}
            ]
        }
    ]
    demo_machines = [
        {"id": "M1", "type": "lathe"},
        {"id": "M2", "type": "mill"},
        {"id": "M3", "type": "drill"}
    ]

    records.append(builder.build_scheduler_sample(
        jobs=demo_jobs,
        machines=demo_machines,
        output=EXAMPLE_OUTPUT_SCHEDULER,
        difficulty="easy",
        source="manual"
    ))

    # Analyzer 样本
    demo_schedule = [
        {"job_id": "J1", "operation_id": "O1_1", "machine_id": "M1", "start_time": 0, "end_time": 10},
        {"job_id": "J1", "operation_id": "O1_2", "machine_id": "M2", "start_time": 10, "end_time": 25},
        {"job_id": "J2", "operation_id": "O2_1", "machine_id": "M1", "start_time": 10, "end_time": 20}
    ]
    demo_disruption = {
        "type": "machine_failure",
        "machine_id": "M2",
        "time": 15,
        "duration": 20,
        "description": "机器 M2 发生故障，预计修复时间 20 分钟"
    }

    records.append(builder.build_analyzer_sample(
        current_schedule=demo_schedule,
        disruption_event=demo_disruption,
        jobs=demo_jobs,
        machines=demo_machines,
        output=EXAMPLE_OUTPUT_ANALYZER,
        difficulty="medium",
        source="manual"
    ))

    # Rescheduler 样本
    records.append(builder.build_rescheduler_sample(
        stable_schedule_part=[
            {"job_id": "J2", "operation_id": "O2_1", "machine_id": "M1", "start_time": 10, "end_time": 20}
        ],
        impacted_operations=[
            {"job_id": "J1", "operation_id": "O1_2"},
            {"job_id": "J3", "operation_id": "O3_1"}
        ],
        jobs=demo_jobs,
        machines=demo_machines,
        current_time=15,
        output=EXAMPLE_OUTPUT_RESCHEDULER,
        difficulty="hard",
        source="manual"
    ))

    return records


def generate_synthetic_samples(
    builder: SFTDatasetBuilder, num_samples: int
) -> List[SFTDataRecord]:
    """生成合成样本"""
    records = []
    num_per_role = num_samples // 3

    # 生成 Scheduler 样本
    for i in range(num_per_role):
        num_jobs = random.randint(2, 5)
        num_machines = random.randint(2, 4)

        jobs = [
            {
                "id": f"J{j+1}",
                "operations": [
                    {
                        "id": f"O{j+1}_{k+1}",
                        "duration": random.randint(5, 20),
                        "eligible_machines": [f"M{m+1}" for m in range(num_machines)]
                    }
                    for k in range(random.randint(2, 4))
                ]
            }
            for j in range(num_jobs)
        ]

        machines = [{"id": f"M{m+1}", "type": "machine"} for m in range(num_machines)]

        records.append(builder.build_scheduler_sample(
            jobs=jobs,
            machines=machines,
            difficulty=random.choice(["easy", "medium", "hard"])
        ))

    # 生成 Analyzer 样本
    for i in range(num_per_role):
        schedule = [
            {
                "job_id": f"J{random.randint(1, 3)}",
                "operation_id": f"O{random.randint(1, 3)}",
                "machine_id": f"M{random.randint(1, 3)}",
                "start_time": j * 10,
                "end_time": (j + 1) * 10
            }
            for j in range(random.randint(3, 6))
        ]

        # 随机选择事件类型
        event_type = random.choice(["machine_failure", "new_job_arrival"])

        if event_type == "machine_failure":
            disruption = {
                "type": "machine_failure",
                "machine_id": f"M{random.randint(1, 3)}",
                "time": random.randint(10, 30),
                "duration": random.randint(10, 30)
            }
        else:  # new_job_arrival
            # 新作业ID = 现有jobs中最大ID + 1（若jobs缺失，则从current_schedule中的job_id提取数字）
            def _extract_max_job_id(jobs_list: List[Dict], sched: List[Dict]) -> int:
                max_id = 0
                # 先从 jobs 中提取（支持 idJob 数字或 id 形如 "J12"）
                for jb in jobs_list or []:
                    if isinstance(jb, dict):
                        if isinstance(jb.get("idJob"), (int, float)):
                            try:
                                max_id = max(max_id, int(jb["idJob"]))
                            except Exception:
                                pass
                        elif isinstance(jb.get("id"), str):
                            import re
                            m = re.search(r"(\d+)", jb["id"])
                            if m:
                                try:
                                    max_id = max(max_id, int(m.group(1)))
                                except Exception:
                                    pass
                # 若 jobs 为空，则从 current_schedule 的 job_id 中提取数字
                for op in sched or []:
                    jid = op.get("job_id")
                    if isinstance(jid, (int, float)):
                        try:
                            max_id = max(max_id, int(jid))
                        except Exception:
                            pass
                    elif isinstance(jid, str):
                        import re
                        m = re.search(r"(\d+)", jid)
                        if m:
                            try:
                                max_id = max(max_id, int(m.group(1)))
                            except Exception:
                                pass
                return max_id

            max_existing = _extract_max_job_id(jobs=[], sched=schedule)
            new_job_id = max_existing + 1
            disruption = {
                "type": "new_job_arrival",
                "time": random.randint(10, 30),
                "new_job": {
                    "idJob": new_job_id,
                    "jobName": f"J{new_job_id}",
                    "operations": [
                        {
                            "idJob": new_job_id,
                            "idOperation": k,
                            "operationName": f"J{new_job_id}O{k}",
                            "cMachines": {
                                f"M{m+1}": random.randint(5, 20)
                                for m in range(random.randint(1, 99))
                            }
                        }
                        for k in range(random.randint(1, 10))
                    ],
                    "AT": random.randint(10, 30),
                    "due_date": random.randint(50, 100),
                    "weight": random.uniform(0.5, 2.0)
                }
            }

        records.append(builder.build_analyzer_sample(
            current_schedule=schedule,
            disruption_event=disruption,
            jobs=[],
            machines=[],
            difficulty=random.choice(["easy", "medium", "hard"])
        ))

    # 生成 Rescheduler 样本
    for i in range(num_per_role):
        stable_part = [
            {
                "job_id": f"J{j+1}",
                "operation_id": f"O{j+1}",
                "machine_id": f"M{random.randint(1, 3)}",
                "start_time": j * 10,
                "end_time": (j + 1) * 10
            }
            for j in range(random.randint(2, 4))
        ]

        impacted = [
            {"job_id": f"J{j+5}", "operation_id": f"O{j+5}"}
            for j in range(random.randint(1, 3))
        ]

        records.append(builder.build_rescheduler_sample(
            stable_schedule_part=stable_part,
            impacted_operations=impacted,
            jobs=[],
            machines=[],
            current_time=random.randint(20, 40),
            difficulty=random.choice(["easy", "medium", "hard"])
        ))

    return records


if __name__ == "__main__":
    main()
