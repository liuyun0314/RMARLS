"""
GRPO 数据集生成脚本
用于构建在线奖励训练（GRPO）和离线偏好数据

使用方法：
    # 生成在线奖励数据
    python build_grpo_dataset.py --mode prompt --input instances.json --output grpo_prompts.jsonl

    # 生成离线偏好数据
    python build_grpo_dataset.py --mode preference --input instances.json --output grpo_pref.jsonl
"""

import json
import argparse
import random
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

from data_generation.schemas import (
    GRPOPromptRecord,
    GRPOPreferenceRecord,
    AgentRole,
    validate_jsonl_file
)
from data_generation.agent_templates import get_agent_config, build_prompt
from data_generation.reward_functions import calculate_reward


class GRPODatasetBuilder:
    """GRPO 数据集构建器"""

    def __init__(self, seed: int = 42):
        self.seed = seed
        random.seed(seed)
        self.counter = {"scheduler": 0, "analyzer": 0, "rescheduler": 0}

    def generate_id(self, role: AgentRole, mode: str) -> str:
        """生成唯一ID"""
        self.counter[role.value] += 1
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        return f"grpo_{mode}_{role.value}_{timestamp}_{self.counter[role.value]:04d}"

    def build_prompt_record(
        self,
        role: AgentRole,
        input_instance: Dict[str, Any],
        reward_refs: Dict[str, Any],
        meta: Optional[Dict[str, Any]] = None
    ) -> GRPOPromptRecord:
        """
        构建 GRPO Prompt 记录（用于在线奖励训练）

        Args:
            role: 智能体角色
            input_instance: 任务输入实例
            reward_refs: 奖励计算所需的参考数据
            meta: 元数据（source, difficulty, tags等）
        """
        config = get_agent_config(role)

        # 构建完整 prompt (仅用于兼容性，训练时会重新构建)
        prompt = build_prompt(role, input_instance)

        if meta is None:
            meta = {
                "source": "simulator",
                "difficulty": "medium",
                "tags": ["dfjsp"]
            }

        record = GRPOPromptRecord(
            id=self.generate_id(role, "prompt"),
            role=role.value,
            system_prefix=config["system_prefix"],
            instruction=config["instruction"],  # 添加 instruction 字段
            input_instance=input_instance,      # 添加 input_instance 字段
            format_spec=config["format_spec"],  # 添加 format_spec 字段
            prompt=prompt,
            reward_refs=reward_refs,
            meta=meta
        )

        return record

    def build_preference_record(
        self,
        role: AgentRole,
        input_instance: Dict[str, Any],
        completions: List[str],
        reward_refs: Dict[str, Any],
        meta: Optional[Dict[str, Any]] = None
    ) -> GRPOPreferenceRecord:
        """
        构建 GRPO Preference 记录（用于离线偏好训练）

        Args:
            role: 智能体角色
            input_instance: 任务输入实例
            completions: 多个候选输出（JSON字符串列表）
            reward_refs: 用于计算奖励和排序的参考数据
            meta: 元数据
        """
        config = get_agent_config(role)

        # 构建完整 prompt
        prompt = build_prompt(role, input_instance)

        # 计算每个 completion 的奖励并排序
        rewards = []
        for completion in completions:
            reward = calculate_reward(role, completion, reward_refs)
            rewards.append(reward)

        # 根据奖励排序（从高到低）
        # ranking[i] 表示 completions[i] 的排名（0=最优，1=次优，...）
        sorted_indices = sorted(range(len(rewards)), key=lambda i: rewards[i], reverse=True)
        ranking = [0] * len(completions)
        for rank, idx in enumerate(sorted_indices):
            ranking[idx] = rank

        if meta is None:
            meta = {
                "source": ["heuristic", "model_sample"],
                "difficulty": "medium",
                "rewards": rewards  # 可选：保存奖励值用于调试
            }

        record = GRPOPreferenceRecord(
            id=self.generate_id(role, "pref"),
            role=role.value,
            system_prefix=config["system_prefix"],
            prompt=prompt,
            completions=completions,
            ranking=ranking,
            meta=meta
        )

        return record

    def build_scheduler_prompt(
        self, jobs: List[Dict], machines: List[Dict], meta: Optional[Dict] = None
    ) -> GRPOPromptRecord:
        """构建 Scheduler 的 GRPO Prompt 记录"""
        input_instance = {
            "jobs": jobs,
            "machines": machines,
            "constraints": {
                "precedence": "工序必须按顺序执行",
                "machine_capacity": "每台机器同一时间只能处理一个工序"
            }
        }

        # 计算总操作数
        total_ops = sum(len(job.get("operations", [])) for job in jobs)

        reward_refs = {
            "total_operations": total_ops,
            "optimal_makespan": None  # 可选：如果已知最优解
        }

        return self.build_prompt_record(AgentRole.SCHEDULER, input_instance, reward_refs, meta)

    def build_analyzer_prompt(
        self,
        current_schedule: List[Dict],
        disruption_event: Dict,
        jobs: List[Dict],
        machines: List[Dict],
        true_impacted: Optional[List[Dict]] = None,
        true_stable: Optional[List[Dict]] = None,
        meta: Optional[Dict] = None
    ) -> GRPOPromptRecord:
        """构建 Analyzer 的 GRPO Prompt 记录"""
        input_instance = {
            "current_schedule": current_schedule,
            "disruption_event": disruption_event,
            "jobs": jobs,
            "machines": machines
        }

        reward_refs = {
            "total_operations": len(current_schedule)
        }

        # 如果提供了真实标签，加入 reward_refs
        if true_impacted is not None:
            reward_refs["true_impacted_operations"] = true_impacted
        if true_stable is not None:
            reward_refs["true_stable_operations"] = true_stable

        return self.build_prompt_record(AgentRole.ANALYZER, input_instance, reward_refs, meta)

    def build_rescheduler_prompt(
        self,
        stable_schedule_part: List[Dict],
        impacted_operations: List[Dict],
        jobs: List[Dict],
        machines: List[Dict],
        current_time: float,
        original_makespan: Optional[float] = None,
        meta: Optional[Dict] = None
    ) -> GRPOPromptRecord:
        """构建 Rescheduler 的 GRPO Prompt 记录"""
        input_instance = {
            "stable_schedule_part": stable_schedule_part,
            "impacted_operations": impacted_operations,
            "jobs": jobs,
            "machines": machines,
            "current_time": current_time
        }

        reward_refs = {
            "required_stable_part": stable_schedule_part,
            "required_reschedule_ops": impacted_operations,
            "original_makespan": original_makespan
        }

        return self.build_prompt_record(AgentRole.RESCHEDULER, input_instance, reward_refs, meta)

    def generate_completions_with_variants(
        self, base_schedule: List[Dict], makespan: float, num_variants: int = 3
    ) -> List[str]:
        """
        生成多个调度方案变体（用于偏好数据）

        方法：
        1. 原始方案（最优）
        2. 随机扰动时间（次优）
        3. 增加 makespan（较差）
        """
        completions = []

        # 1. 原始方案
        completions.append(json.dumps({
            "schedule": base_schedule,
            "makespan": makespan
        }, ensure_ascii=False))

        # 2. 轻微扰动
        perturbed_schedule = []
        for op in base_schedule:
            perturbation = random.randint(-2, 2)
            perturbed_schedule.append({
                **op,
                "start_time": max(0, op["start_time"] + perturbation),
                "end_time": max(op["start_time"] + 1, op["end_time"] + perturbation)
            })
        perturbed_makespan = max([op["end_time"] for op in perturbed_schedule], default=0)
        completions.append(json.dumps({
            "schedule": perturbed_schedule,
            "makespan": perturbed_makespan
        }, ensure_ascii=False))

        # 3. 较差方案（增加 makespan）
        worse_schedule = []
        for op in base_schedule:
            worse_schedule.append({
                **op,
                "start_time": op["start_time"] + 5,
                "end_time": op["end_time"] + 5
            })
        worse_makespan = makespan + 10
        completions.append(json.dumps({
            "schedule": worse_schedule,
            "makespan": worse_makespan
        }, ensure_ascii=False))

        return completions[:num_variants]

    def save_prompt_records(self, records: List[GRPOPromptRecord], output_path: str):
        """保存 GRPO Prompt 记录到 JSONL 文件"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            for record in records:
                f.write(record.to_json() + '\n')

        print(f"✓ 已保存 {len(records)} 条 GRPO Prompt 数据到: {output_path}")

        # 验证文件
        is_valid, errors = validate_jsonl_file(str(output_file), "grpo_prompt")
        if is_valid:
            print(f"✓ 数据验证通过")
        else:
            print(f"✗ 数据验证失败:")
            for error in errors[:5]:
                print(f"  - {error}")

    def save_preference_records(self, records: List[GRPOPreferenceRecord], output_path: str):
        """保存 GRPO Preference 记录到 JSONL 文件"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            for record in records:
                f.write(record.to_json() + '\n')

        print(f"✓ 已保存 {len(records)} 条 GRPO Preference 数据到: {output_path}")

        # 验证文件
        is_valid, errors = validate_jsonl_file(str(output_file), "grpo_pref")
        if is_valid:
            print(f"✓ 数据验证通过")
        else:
            print(f"✗ 数据验证失败:")
            for error in errors[:5]:
                print(f"  - {error}")

    def build_from_instances_prompt(self, instances: List[Dict]) -> List[GRPOPromptRecord]:
        """
        从实例列表批量构建 GRPO Prompt 数据

        针对每个实例生成所有三种角色的数据:
        - 1个 Scheduler 样本: 直接生成初始调度方案
        - 2个 Analyzer 样本: 新作业到达 + 机器损坏
        - 2个 Rescheduler 样本: 针对上述2个分析场景生成重调度方案

        因此,300个实例将生成: 300个scheduler + 600个analyzer + 600个rescheduler = 1500个样本
        """
        records = []

        for idx, instance in enumerate(instances):
            jobs = instance.get("jobs", [])
            machines = instance.get("machines", [])
            difficulty = instance.get("difficulty", "medium")
            source = instance.get("source", "simulator")

            # 1. 生成 Scheduler Prompt
            total_ops = sum(len(job.get("operations", [])) for job in jobs)
            scheduler_record = self.build_scheduler_prompt(
                jobs=jobs,
                machines=machines,
                meta={"source": source, "difficulty": difficulty, "tags": ["dfjsp", "initial-schedule"]}
            )
            records.append(scheduler_record)

            # 生成初始调度方案用于后续分析
            initial_schedule = self._generate_simple_schedule(jobs, machines)

            # 2. 生成 Analyzer Prompt (新作业到达 + 机器损坏)
            # 2.1 新作业到达场景
            new_job_time = random.randint(10, max(30, len(initial_schedule) * 5))
            new_job_id = self._get_next_job_id(jobs)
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
                                machine.get("Mname", machine.get("id", f"M{i}")): random.randint(0, 99)
                                for i, machine in enumerate(random.sample(machines, random.randint(1, len(machines)) if len(machines) > 0 else 1))
                            }
                        }
                        for k in range(random.randint(2, min(5, len(jobs[0].get("operations", [])) if jobs else 3)))
                    ],
                    "AT": new_job_time,
                    "due_date": new_job_time + random.randint(50, 100),
                    "weight": random.uniform(0.5, 2.0)
                }
            }

            # 计算 ground truth 用于奖励计算
            stable_new_job, impacted_new_job = self._analyze_disruption(initial_schedule, new_job_disruption)

            analyzer_new_job = self.build_analyzer_prompt(
                current_schedule=initial_schedule,
                disruption_event=new_job_disruption,
                jobs=jobs,
                machines=machines,
                true_impacted=impacted_new_job,
                true_stable=stable_new_job,
                meta={"source": source, "difficulty": difficulty, "tags": ["dfjsp", "analyzer", "new_job_arrival"]}
            )
            records.append(analyzer_new_job)

            # 2.2 机器损坏场景
            if machines:
                affected_machine = machines[random.randint(0, len(machines)-1)]
                affected_machine_id = affected_machine.get("Mname", affected_machine.get("id", "M1"))
                machine_failure_time = random.randint(10, max(30, len(initial_schedule) * 5))
                machine_failure_disruption = {
                    "type": "machine_failure",
                    "machine_id": affected_machine_id,
                    "time": machine_failure_time,
                    "duration": random.randint(10, 30),
                    "description": f"机器 {affected_machine_id} 发生故障"
                }

                # 计算 ground truth 用于奖励计算
                stable_failure, impacted_failure = self._analyze_disruption(initial_schedule, machine_failure_disruption)

                analyzer_machine_failure = self.build_analyzer_prompt(
                    current_schedule=initial_schedule,
                    disruption_event=machine_failure_disruption,
                    jobs=jobs,
                    machines=machines,
                    true_impacted=impacted_failure,
                    true_stable=stable_failure,
                    meta={"source": source, "difficulty": difficulty, "tags": ["dfjsp", "analyzer", "machine_failure"]}
                )
                records.append(analyzer_machine_failure)

                # 3. 生成 Rescheduler Prompt (针对两个场景)
                # 3.1 针对新作业到达的重调度
                stable_new_job, impacted_new_job = self._analyze_disruption(initial_schedule, new_job_disruption)
                rescheduler_new_job = self.build_rescheduler_prompt(
                    stable_schedule_part=stable_new_job,
                    impacted_operations=impacted_new_job,
                    jobs=jobs,
                    machines=machines,
                    current_time=new_job_time,
                    meta={"source": source, "difficulty": difficulty, "tags": ["dfjsp", "rescheduler", "new_job_arrival"]}
                )
                records.append(rescheduler_new_job)

                # 3.2 针对机器故障的重调度
                stable_failure, impacted_failure = self._analyze_disruption(initial_schedule, machine_failure_disruption)
                rescheduler_failure = self.build_rescheduler_prompt(
                    stable_schedule_part=stable_failure,
                    impacted_operations=impacted_failure,
                    jobs=jobs,
                    machines=machines,
                    current_time=machine_failure_time,
                    meta={"source": source, "difficulty": difficulty, "tags": ["dfjsp", "rescheduler", "machine_failure"]}
                )
                records.append(rescheduler_failure)

        return records

    def build_from_instances_preference(self, instances: List[Dict]) -> List[GRPOPreferenceRecord]:
        """
        从实例列表批量构建 GRPO Preference 数据

        针对每个实例生成所有三种角色的数据:
        - 1个 Scheduler 样本: 直接生成初始调度方案
        - 2个 Analyzer 样本: 新作业到达 + 机器损坏
        - 2个 Rescheduler 样本: 针对上述2个分析场景生成重调度方案

        因此,300个实例将生成: 300个scheduler + 600个analyzer + 600个rescheduler = 1500个样本
        """
        records = []

        for idx, instance in enumerate(instances):
            jobs = instance.get("jobs", [])
            machines = instance.get("machines", [])
            difficulty = instance.get("difficulty", "medium")
            source = instance.get("source", "simulator")

            # 1. 生成 Scheduler Preference
            initial_schedule = self._generate_simple_schedule(jobs, machines)
            makespan = max([op["end_time"] for op in initial_schedule], default=0)
            completions = self.generate_completions_with_variants(initial_schedule, makespan)

            input_instance = {
                "jobs": jobs,
                "machines": machines,
                "constraints": {
                    "precedence": "工序必须按顺序执行",
                    "machine_capacity": "每台机器同一时间只能处理一个工序"
                }
            }
            total_ops = sum(len(job.get("operations", [])) for job in jobs)
            reward_refs = {"total_operations": total_ops}

            scheduler_pref = self.build_preference_record(
                role=AgentRole.SCHEDULER,
                input_instance=input_instance,
                completions=completions,
                reward_refs=reward_refs,
                meta={"source": [source, "heuristic"], "difficulty": difficulty, "tags": ["dfjsp", "scheduler"]}
            )
            records.append(scheduler_pref)

            # 2. 生成 Analyzer Preference (新作业到达 + 机器损坏)
            # 2.1 新作业到达场景
            new_job_time = random.randint(10, max(30, len(initial_schedule) * 5))
            new_job_id = self._get_next_job_id(jobs)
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
                                machine.get("Mname", machine.get("id", f"M{i}")): random.randint(0, 99)
                                for i, machine in enumerate(random.sample(machines, random.randint(1, len(machines)) if len(machines) > 0 else 1))
                            }
                        }
                        for k in range(random.randint(2, min(5, len(jobs[0].get("operations", [])) if jobs else 3)))
                    ],
                    "AT": new_job_time,
                    "due_date": new_job_time + random.randint(50, 100),
                    "weight": random.uniform(0.5, 2.0)
                }
            }

            stable_new_job, impacted_new_job = self._analyze_disruption(initial_schedule, new_job_disruption)
            analyzer_completions = self._generate_analyzer_variants(stable_new_job, impacted_new_job)

            analyzer_input = {
                "current_schedule": initial_schedule,
                "disruption_event": new_job_disruption,
                "jobs": jobs,
                "machines": machines
            }
            analyzer_reward_refs = {
                "total_operations": len(initial_schedule),
                "true_impacted_operations": impacted_new_job,
                "true_stable_operations": stable_new_job
            }

            analyzer_new_job_pref = self.build_preference_record(
                role=AgentRole.ANALYZER,
                input_instance=analyzer_input,
                completions=analyzer_completions,
                reward_refs=analyzer_reward_refs,
                meta={"source": [source, "rule_based"], "difficulty": difficulty, "tags": ["dfjsp", "analyzer", "new_job_arrival"]}
            )
            records.append(analyzer_new_job_pref)

            # 2.2 机器损坏场景
            if machines:
                affected_machine = machines[random.randint(0, len(machines)-1)]
                affected_machine_id = affected_machine.get("Mname", affected_machine.get("id", "M1"))
                machine_failure_time = random.randint(10, max(30, len(initial_schedule) * 5))
                machine_failure_disruption = {
                    "type": "machine_failure",
                    "machine_id": affected_machine_id,
                    "time": machine_failure_time,
                    "duration": random.randint(10, 30)
                }

                stable_failure, impacted_failure = self._analyze_disruption(initial_schedule, machine_failure_disruption)
                analyzer_completions_failure = self._generate_analyzer_variants(stable_failure, impacted_failure)

                analyzer_input_failure = {
                    "current_schedule": initial_schedule,
                    "disruption_event": machine_failure_disruption,
                    "jobs": jobs,
                    "machines": machines
                }
                analyzer_reward_refs_failure = {
                    "total_operations": len(initial_schedule),
                    "true_impacted_operations": impacted_failure,
                    "true_stable_operations": stable_failure
                }

                analyzer_failure_pref = self.build_preference_record(
                    role=AgentRole.ANALYZER,
                    input_instance=analyzer_input_failure,
                    completions=analyzer_completions_failure,
                    reward_refs=analyzer_reward_refs_failure,
                    meta={"source": [source, "rule_based"], "difficulty": difficulty, "tags": ["dfjsp", "analyzer", "machine_failure"]}
                )
                records.append(analyzer_failure_pref)

                # 3. 生成 Rescheduler Preference (针对两个场景)
                # 3.1 针对新作业到达的重调度
                rescheduler_schedule = self._generate_rescheduler_output(stable_new_job, impacted_new_job, new_job_time)
                rescheduler_completions = self.generate_completions_with_variants(
                    rescheduler_schedule["schedule"],
                    rescheduler_schedule["makespan"]
                )

                rescheduler_input = {
                    "stable_schedule_part": stable_new_job,
                    "impacted_operations": impacted_new_job,
                    "jobs": jobs,
                    "machines": machines,
                    "current_time": new_job_time
                }
                rescheduler_reward_refs = {
                    "required_stable_part": stable_new_job,
                    "required_reschedule_ops": impacted_new_job
                }

                rescheduler_new_job_pref = self.build_preference_record(
                    role=AgentRole.RESCHEDULER,
                    input_instance=rescheduler_input,
                    completions=rescheduler_completions,
                    reward_refs=rescheduler_reward_refs,
                    meta={"source": [source, "heuristic"], "difficulty": difficulty, "tags": ["dfjsp", "rescheduler", "new_job_arrival"]}
                )
                records.append(rescheduler_new_job_pref)

                # 3.2 针对机器故障的重调度
                rescheduler_schedule_failure = self._generate_rescheduler_output(stable_failure, impacted_failure, machine_failure_time)
                rescheduler_completions_failure = self.generate_completions_with_variants(
                    rescheduler_schedule_failure["schedule"],
                    rescheduler_schedule_failure["makespan"]
                )

                rescheduler_input_failure = {
                    "stable_schedule_part": stable_failure,
                    "impacted_operations": impacted_failure,
                    "jobs": jobs,
                    "machines": machines,
                    "current_time": machine_failure_time
                }
                rescheduler_reward_refs_failure = {
                    "required_stable_part": stable_failure,
                    "required_reschedule_ops": impacted_failure
                }

                rescheduler_failure_pref = self.build_preference_record(
                    role=AgentRole.RESCHEDULER,
                    input_instance=rescheduler_input_failure,
                    completions=rescheduler_completions_failure,
                    reward_refs=rescheduler_reward_refs_failure,
                    meta={"source": [source, "heuristic"], "difficulty": difficulty, "tags": ["dfjsp", "rescheduler", "machine_failure"]}
                )
                records.append(rescheduler_failure_pref)

        return records

    def _get_next_job_id(self, jobs: List[Dict]) -> int:
        """获取下一个作业ID"""
        max_id = 0
        for job in jobs:
            job_id = job.get("idJob", job.get("id"))
            if isinstance(job_id, (int, float)):
                max_id = max(max_id, int(job_id))
            elif isinstance(job_id, str):
                import re
                match = re.search(r"(\d+)", job_id)
                if match:
                    max_id = max(max_id, int(match.group(1)))
        return max_id + 1

    def _generate_simple_schedule(self, jobs: List[Dict], machines: List[Dict]) -> List[Dict]:
        """生成简单的调度方案"""
        schedule = []
        current_time = {}

        for machine in machines:
            machine_id = machine.get("Mname", machine.get("id", "M1"))
            current_time[machine_id] = 0

        for job in jobs:
            job_id = job.get("idJob", job.get("id", "J1"))
            job_time = 0
            for op in job.get("operations", []):
                cMachines = op.get("cMachines", {})
                if cMachines:
                    machine_id = list(cMachines.keys())[0]
                    duration = list(cMachines.values())[0]
                else:
                    machine_id = machines[0].get("Mname", machines[0].get("id", "M1")) if machines else "M1"
                    duration = op.get("duration", 10)

                start_time = max(job_time, current_time.get(machine_id, 0))
                end_time = start_time + duration

                schedule.append({
                    "job_id": job_id,
                    "operation_id": op.get("idOperation", op.get("id", "O1")),
                    "machine_id": machine_id,
                    "start_time": start_time,
                    "end_time": end_time
                })

                current_time[machine_id] = end_time
                job_time = end_time

        return schedule

    def _analyze_disruption(self, current_schedule: List[Dict], disruption_event: Dict):
        """分析干扰事件,返回受影响操作和稳定部分"""
        impacted_operations = []

        event_type = disruption_event.get("type")
        event_time = disruption_event.get("time", 0)

        if event_type == "machine_failure":
            affected_machine = disruption_event.get("machine_id")
            for op in current_schedule:
                if op.get("machine_id") == affected_machine and op.get("start_time", 0) >= event_time:
                    impacted_operations.append({
                        "job_id": op["job_id"],
                        "operation_id": op["operation_id"],
                        "reason": f"机器 {affected_machine} 发生故障",
                        "impact_type": "blocked"
                    })

        elif event_type == "new_job_arrival":
            for op in current_schedule:
                if op.get("start_time", 0) >= event_time:
                    impacted_operations.append({
                        "job_id": op["job_id"],
                        "operation_id": op["operation_id"],
                        "reason": "新作业到达需要重新调度",
                        "impact_type": "delayed"
                    })

        # 计算稳定部分：排除受影响的操作
        impacted_op_keys = {(op["job_id"], op["operation_id"]) for op in impacted_operations}
        stable_schedule_part = [
            op for op in current_schedule
            if (op["job_id"], op["operation_id"]) not in impacted_op_keys
        ]

        return stable_schedule_part, impacted_operations

    def _generate_rescheduler_output(self, stable_schedule_part: List[Dict], impacted_operations: List[Dict], current_time: float) -> Dict:
        """生成重调度输出"""
        schedule = list(stable_schedule_part)
        start_time = max([op["end_time"] for op in stable_schedule_part], default=current_time)

        for impacted in impacted_operations:
            duration = 10
            schedule.append({
                "job_id": impacted["job_id"],
                "operation_id": impacted["operation_id"],
                "machine_id": "M1",
                "start_time": start_time,
                "end_time": start_time + duration
            })
            start_time += duration

        makespan = max([op["end_time"] for op in schedule], default=0)

        return {
            "schedule": schedule,
            "makespan": makespan
        }

    def _generate_analyzer_variants(self, stable_part: List[Dict], impacted_ops: List[Dict], num_variants: int = 3) -> List[str]:
        """生成分析器的多个变体"""
        completions = []

        # 1. 正确的分析
        completions.append(json.dumps({
            "impacted_operations": impacted_ops
        }, ensure_ascii=False))

        # 2. 遗漏部分受影响操作
        if len(impacted_ops) > 1:
            partial_impacted = impacted_ops[:len(impacted_ops)//2]
            completions.append(json.dumps({
                "impacted_operations": partial_impacted
            }, ensure_ascii=False))

        # 3. 过度标记受影响操作（包括一些本不应该受影响的操作）
        # 从stable_part中提取(job_id, operation_id)并添加reason和impact_type
        extra_ops = []
        for op in stable_part[:min(2, len(stable_part))]:
            extra_ops.append({
                "job_id": op["job_id"],
                "operation_id": op["operation_id"],
                "reason": "误判为受影响",
                "impact_type": "delayed"
            })
        extra_impacted = impacted_ops + extra_ops
        completions.append(json.dumps({
            "impacted_operations": extra_impacted
        }, ensure_ascii=False))

        return completions[:num_variants]


def generate_demo_prompt_samples(builder: GRPODatasetBuilder) -> List[GRPOPromptRecord]:
    """生成演示 Prompt 样本"""
    records = []

    # Scheduler Prompt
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

    records.append(builder.build_scheduler_prompt(
        jobs=demo_jobs,
        machines=demo_machines,
        meta={"source": "manual", "difficulty": "easy", "tags": ["demo", "scheduler"]}
    ))

    # Analyzer Prompt - machine_failure 示例
    demo_schedule = [
        {"job_id": "J1", "operation_id": "O1_1", "machine_id": "M1", "start_time": 0, "end_time": 10},
        {"job_id": "J1", "operation_id": "O1_2", "machine_id": "M2", "start_time": 10, "end_time": 25},
        {"job_id": "J2", "operation_id": "O2_1", "machine_id": "M1", "start_time": 10, "end_time": 20}
    ]
    demo_disruption_machine_failure = {
        "type": "machine_failure",
        "machine_id": "M2",
        "time": 15,
        "duration": 20
    }

    records.append(builder.build_analyzer_prompt(
        current_schedule=demo_schedule,
        disruption_event=demo_disruption_machine_failure,
        jobs=demo_jobs,
        machines=demo_machines,
        true_impacted=[{"job_id": "J1", "operation_id": "O1_2"}],
        true_stable=[
            {"job_id": "J1", "operation_id": "O1_1"},
            {"job_id": "J2", "operation_id": "O2_1"}
        ],
        meta={"source": "manual", "difficulty": "medium", "tags": ["demo", "analyzer", "machine_failure"]}
    ))

    # Analyzer Prompt - new_job_arrival 示例
    # 计算新作业ID：取当前jobs中最大ID+1（支持 demo_jobs 中 id 形如 "J1"）
    import re as _re
    _max_id = 0
    for _jb in demo_jobs:
        _jid = _jb.get("id")
        if isinstance(_jid, str):
            _m = _re.search(r"(\d+)", _jid)
            if _m:
                try:
                    _max_id = max(_max_id, int(_m.group(1)))
                except Exception:
                    pass
    _new_id = _max_id + 1

    demo_disruption_new_job = {
        "type": "new_job_arrival",
        "time": 15,
        "new_job": {
            "idJob": _new_id,
            "jobName": f"J{_new_id}",
            "operations": [
                {
                    "idJob": _new_id,
                    "idOperation": 0,
                    "operationName": f"J{_new_id}O0",
                    "cMachines": {
                        "M1": 8,
                        "M2": 10
                    }
                },
                {
                    "idJob": _new_id,
                    "idOperation": 1,
                    "operationName": f"J{_new_id}O1",
                    "cMachines": {
                        "M3": 12
                    }
                }
            ],
            "AT": 15,
            "due_date": 50,
            "weight": 1.5
        }
    }

    records.append(builder.build_analyzer_prompt(
        current_schedule=demo_schedule,
        disruption_event=demo_disruption_new_job,
        jobs=demo_jobs,
        machines=demo_machines,
        true_impacted=[{"job_id": "J1", "operation_id": "O1_2"}],
        true_stable=[
            {"job_id": "J1", "operation_id": "O1_1"}
        ],
        meta={"source": "manual", "difficulty": "medium", "tags": ["demo", "analyzer", "new_job_arrival"]}
    ))

    # Rescheduler Prompt
    records.append(builder.build_rescheduler_prompt(
        stable_schedule_part=[
            {"job_id": "J2", "operation_id": "O2_1", "machine_id": "M1", "start_time": 10, "end_time": 20}
        ],
        impacted_operations=[{"job_id": "J1", "operation_id": "O1_2"}],
        jobs=demo_jobs,
        machines=demo_machines,
        current_time=15,
        original_makespan=30,
        meta={"source": "manual", "difficulty": "hard", "tags": ["demo", "rescheduler"]}
    ))

    return records


def generate_demo_preference_samples(builder: GRPODatasetBuilder) -> List[GRPOPreferenceRecord]:
    """生成演示 Preference 样本"""
    records = []

    # Scheduler Preference
    demo_jobs = [
        {
            "id": "J1",
            "operations": [
                {"id": "O1_1", "duration": 10, "eligible_machines": ["M1"]},
                {"id": "O1_2", "duration": 15, "eligible_machines": ["M2"]}
            ]
        }
    ]
    demo_machines = [{"id": "M1"}, {"id": "M2"}]

    base_schedule = [
        {"job_id": "J1", "operation_id": "O1_1", "machine_id": "M1", "start_time": 0, "end_time": 10},
        {"job_id": "J1", "operation_id": "O1_2", "machine_id": "M2", "start_time": 10, "end_time": 25}
    ]

    completions = builder.generate_completions_with_variants(base_schedule, 25)

    input_instance = {
        "jobs": demo_jobs,
        "machines": demo_machines,
        "constraints": {"precedence": "工序必须按顺序执行"}
    }

    reward_refs = {"total_operations": 2}

    records.append(builder.build_preference_record(
        role=AgentRole.SCHEDULER,
        input_instance=input_instance,
        completions=completions,
        reward_refs=reward_refs,
        meta={"source": ["heuristic", "GA"], "difficulty": "easy", "tags": ["demo"]}
    ))

    return records


def main():
    parser = argparse.ArgumentParser(description="构建 GRPO 训练数据集")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["prompt", "preference", "both"],
        default="prompt",
        help="生成模式: prompt (在线奖励) | preference (离线偏好) | both"
    )
    parser.add_argument(
        "--input",
        type=str,
        default='/home/yunliu/Code/5/dfjsp-llm/data_jsons',
        help="输入实例文件路径（JSON格式或目录）"
    )
    parser.add_argument(
        "--output",
        type=str,
        default='/home/yunliu/Code/5/dfjsp-llm/data_generation/grpo_data.jsonl',
        help="输出 JSONL 文件路径"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=336,     # 因为输入文件夹下有json文件中存储的不是实例信息，过滤调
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
        default=False,
        # action="store_true",
        help="生成演示样本"
    )

    args = parser.parse_args()

    builder = GRPODatasetBuilder(seed=args.seed)

    # 加载实例
    instances = []
    if args.input and not args.demo:
        input_path = Path(args.input)
        if input_path.is_dir():
            print(f"=== 从目录递归加载实例: {args.input} ===\n")
            json_files = sorted(input_path.rglob("*.json"))
            print(f"找到 {len(json_files)} 个 JSON 文件\n")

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
        else:
            print(f"=== 从文件加载实例: {args.input} ===\n")
            with open(input_path, 'r', encoding='utf-8') as f:
                instance_data = json.load(f)
                if isinstance(instance_data, dict):
                    instances = [instance_data]
                elif isinstance(instance_data, list):
                    instances = instance_data

    instances = instances[:args.num_samples]
    if args.mode == "prompt" or args.mode == "both":
        if args.demo:
            print("=== 生成演示 Prompt 样本 ===\n")
            prompt_records = generate_demo_prompt_samples(builder)
        elif instances:
            print(f"=== 从 {len(instances)} 个实例生成 Prompt 样本 ===\n")
            prompt_records = builder.build_from_instances_prompt(instances)
        else:
            print(f"=== 生成 {args.num_samples} 个演示 Prompt 样本 ===\n")
            prompt_records = generate_demo_prompt_samples(builder)

        output_path = args.output or "grpo_prompts.jsonl"
        builder.save_prompt_records(prompt_records, output_path)

        # 统计信息
        role_counts = {}
        for record in prompt_records:
            role_counts[record.role] = role_counts.get(record.role, 0) + 1
        print(f"\n统计信息 (Prompts):")
        print(f"  总样本数: {len(prompt_records)}")
        for role, count in role_counts.items():
            print(f"  {role}: {count}")

    if args.mode == "preference" or args.mode == "both":
        if args.demo:
            print("\n=== 生成演示 Preference 样本 ===\n")
            pref_records = generate_demo_preference_samples(builder)
        elif instances:
            print(f"\n=== 从 {len(instances)} 个实例生成 Preference 样本 ===\n")
            pref_records = builder.build_from_instances_preference(instances)
        else:
            print(f"\n=== 生成 {args.num_samples} 个演示 Preference 样本 ===\n")
            pref_records = generate_demo_preference_samples(builder)

        output_path = args.output if args.mode == "preference" else "grpo_pref.jsonl"
        builder.save_preference_records(pref_records, output_path)

        # 统计信息
        role_counts = {}
        for record in pref_records:
            role_counts[record.role] = role_counts.get(record.role, 0) + 1
        print(f"\n统计信息 (Preferences):")
        print(f"  总样本数: {len(pref_records)}")
        for role, count in role_counts.items():
            print(f"  {role}: {count}")


if __name__ == "__main__":
    main()
