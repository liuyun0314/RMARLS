"""
初始调度生成器智能体
"""
import json
import logging
from typing import Dict, Any, List
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent))

from .base_agent import BaseAgent
from prompts.scheduler_generator_prompt import format_scheduler_prompt

logger = logging.getLogger(__name__)

class SchedulerGenerator(BaseAgent):
    """初始调度生成器智能体"""

    def __init__(self, model_path: str = None):
        super().__init__("scheduler_generator", model_path)

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理调度生成请求"""
        try:
            # 验证输入数据
            if not self._validate_input(input_data):
                raise ValueError("Invalid input data for scheduler generator")

            # 构建prompt
            prompt = format_scheduler_prompt(input_data)
            logger.info(f"Generated prompt length: {len(prompt)}")
            logger.info(f"Prompt ending (last 200 chars): {prompt[-200:]}")

            # 生成调度方案
            response = self.generate_response(prompt)

            # 记录原始响应用于调试
            logger.info(f"="*80)
            logger.info(f"Raw LLM response (first 500 chars):")
            logger.info(f"{response[:500]}")
            logger.info(f"="*80)
            logger.info(f"Raw LLM response (last 300 chars):")
            logger.info(f"{response[-300:]}")
            logger.info(f"="*80)

            # 解析响应
            logger.info("Parsing JSON response...")
            # schedule_data = self.parse_json_response(response)
            schedule_data = self.extract_first_json(response)
            logger.info(f"Parsed data type: {type(schedule_data)}")
            logger.info(f"Parsed data keys: {schedule_data.keys() if isinstance(schedule_data, dict) else 'Not a dict'}")

            # 如果响应是直接的调度数组
            if isinstance(schedule_data, list):
                schedule = schedule_data
            elif "schedule" in schedule_data:
                schedule = schedule_data["schedule"]
            elif "updated_schedule" in schedule_data:
                schedule = schedule_data["updated_schedule"]
            else:
                # 尝试找到包含调度信息的字段
                schedule = None
                for key, value in schedule_data.items():
                    if isinstance(value, list) and len(value) > 0:
                        if self._is_schedule_format(value):
                            schedule = value
                            break

                if schedule is None:
                    raise ValueError("No valid schedule found in response")

            # 验证和修复调度方案
            validated_schedule = self._validate_and_fix_schedule(schedule, input_data)

            # 计算性能指标
            metrics = self._calculate_metrics(validated_schedule, input_data)

            return {
                "status": "success",
                "schedule": validated_schedule,
                "metrics": metrics,
                "agent": "scheduler_generator"
            }

        except Exception as e:
            logger.error(f"Scheduler generator process failed: {e}")
            return {
                "status": "error",
                "error": str(e),
                "agent": "scheduler_generator"
            }

    def _validate_input(self, input_data: Dict[str, Any]) -> bool:
        """验证输入数据格式"""
        required_fields = ["jobs", "machines"]
        for field in required_fields:
            if field not in input_data:
                logger.error(f"Missing required field: {field}")
                return False

        # 验证作业格式
        for job in input_data["jobs"]:
            required_job_fields = ["idJob", "jobName", "operations"]
            for field in required_job_fields:
                if field not in job:
                    logger.error(f"Missing job field: {field}")
                    return False

            # 验证工序格式
            for operation in job["operations"]:
                required_op_fields = ["idJob", "idOperation", "operationName", "cMachines"]
                for field in required_op_fields:
                    if field not in operation:
                        logger.error(f"Missing operation field: {field}")
                        return False

        return True

    def _is_schedule_format(self, data: List) -> bool:
        """检查数据是否为调度格式"""
        if not data or not isinstance(data, list):
            return False

        # 检查第一个元素是否包含调度字段
        first_item = data[0]
        if not isinstance(first_item, dict):
            return False

        # 支持两种格式：训练格式(job_id, operation_id, machine_id)和旧格式(idJob, idOperation, assignedMachine)
        training_format_fields = ["job_id", "operation_id", "machine_id"]
        old_format_fields = ["idJob", "idOperation", "assignedMachine"]

        return (all(field in first_item for field in training_format_fields) or
                all(field in first_item for field in old_format_fields))

    def _validate_and_fix_schedule(self, schedule: List[Dict], input_data: Dict[str, Any]) -> List[Dict]:
        """验证和修复调度方案"""
        operations_map = {}
        machines_set = set(m["Mname"] for m in input_data["machines"])

        # 构建工序映射
        for job in input_data["jobs"]:
            for op in job["operations"]:
                key = (op["idJob"], op["idOperation"])
                operations_map[key] = op

        fixed_schedule = []
        machine_timeline = {m: [] for m in machines_set}

        # 按作业和工序顺序排序
        schedule.sort(key=lambda x: (x.get("idJob", 0), x.get("idOperation", 0)))

        job_last_end_time = {}

        for scheduled_op in schedule:
            try:
                # 获取基本信息 - 支持两种格式
                # 训练格式: job_id, operation_id, machine_id
                # 旧格式: idJob, idOperation, assignedMachine
                job_id = scheduled_op.get("idJob") or scheduled_op.get("job_id")
                op_id = scheduled_op.get("idOperation") or scheduled_op.get("operation_id")
                machine = scheduled_op.get("assignedMachine") or scheduled_op.get("machine_id")

                if None in [job_id, op_id, machine]:
                    logger.warning(f"Incomplete operation info: {scheduled_op}")
                    continue

                # 检查机器是否存在
                if machine not in machines_set:
                    logger.warning(f"Invalid machine {machine}, using first candidate")
                    # 使用第一个候选机器
                    original_op = operations_map.get((job_id, op_id))
                    if original_op and original_op["cMachines"]:
                        machine = list(original_op["cMachines"].keys())[0]
                    else:
                        continue

                # 获取处理时间
                original_op = operations_map.get((job_id, op_id))
                if not original_op:
                    logger.warning(f"Operation not found: J{job_id}O{op_id}")
                    continue

                if machine not in original_op["cMachines"]:
                    logger.warning(f"Machine {machine} not in candidates for {original_op['operationName']}")
                    machine = list(original_op["cMachines"].keys())[0]

                duration = original_op["cMachines"][machine]

                # 计算最早开始时间
                job_arrival_time = next(
                    (job.get("AT", 0) for job in input_data["jobs"] if job["idJob"] == job_id), 0
                )

                earliest_start = max(
                    job_arrival_time,
                    job_last_end_time.get(job_id, 0)
                )

                # 在机器上找到合适的时间窗口
                machine_timeline[machine].sort(key=lambda x: x[0])
                start_time = earliest_start

                for existing_start, existing_end in machine_timeline[machine]:
                    if start_time + duration <= existing_start:
                        break
                    start_time = max(start_time, existing_end)

                end_time = start_time + duration

                # 创建修复后的工序
                fixed_op = {
                    "idJob": job_id,
                    "idOperation": op_id,
                    "operationName": original_op["operationName"],
                    "assignedMachine": machine,
                    "begin_time": start_time,
                    "end_time": end_time,
                    "duration": duration
                }

                fixed_schedule.append(fixed_op)
                machine_timeline[machine].append((start_time, end_time))
                job_last_end_time[job_id] = end_time

            except Exception as e:
                logger.error(f"Error processing operation {scheduled_op}: {e}")
                continue

        logger.info(f"Fixed schedule with {len(fixed_schedule)} operations")
        return fixed_schedule

    def _calculate_metrics(self, schedule: List[Dict], input_data: Dict[str, Any]) -> Dict[str, Any]:
        """计算调度方案的性能指标"""
        if not schedule:
            return {"makespan": float('inf'), "machine_utilization": {}, "total_idle_time": 0}

        # 计算makespan
        makespan = max(op["end_time"] for op in schedule)

        # 计算机器利用率
        machine_utilization = {}
        machine_work_time = {}
        machine_names = set(m["Mname"] for m in input_data["machines"])

        for machine in machine_names:
            machine_ops = [op for op in schedule if op["assignedMachine"] == machine]
            work_time = sum(op["duration"] for op in machine_ops)
            utilization = (work_time / makespan) if makespan > 0 else 0

            machine_utilization[machine] = round(utilization * 100, 2)
            machine_work_time[machine] = work_time

        # 计算总空闲时间
        total_work_time = sum(machine_work_time.values())
        total_available_time = len(machine_names) * makespan
        total_idle_time = total_available_time - total_work_time

        # 计算平均延迟
        job_completion_times = {}
        for op in schedule:
            job_id = op["idJob"]
            job_completion_times[job_id] = max(
                job_completion_times.get(job_id, 0),
                op["end_time"]
            )

        total_delay = 0
        job_count = 0
        for job in input_data["jobs"]:
            job_id = job["idJob"]
            if job_id in job_completion_times:
                due_date = job.get("due_date", makespan)
                delay = max(0, job_completion_times[job_id] - due_date)
                total_delay += delay
                job_count += 1

        avg_delay = total_delay / job_count if job_count > 0 else 0

        return {
            "makespan": makespan,
            "machine_utilization": machine_utilization,
            "total_idle_time": total_idle_time,
            "average_delay": avg_delay,
            "total_operations": len(schedule)
        }

    def validate_output(self, output_data: Dict[str, Any]) -> bool:
        """验证输出数据"""
        if output_data.get("status") == "error":
            return False

        schedule = output_data.get("schedule", [])
        if not schedule:
            logger.error("Empty schedule generated")
            return False

        # 检查调度格式
        required_fields = ["idJob", "idOperation", "assignedMachine", "begin_time", "end_time", "duration"]
        for op in schedule:
            if not all(field in op for field in required_fields):
                logger.error(f"Missing fields in operation: {op}")
                return False

        # 检查时间一致性
        for op in schedule:
            if op["end_time"] != op["begin_time"] + op["duration"]:
                logger.error(f"Time inconsistency in operation: {op}")
                return False

        logger.info("Schedule validation passed")
        return True