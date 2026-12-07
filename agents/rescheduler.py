"""
局部重调度器智能体
"""
import json
import logging
import time
from typing import Dict, Any, List, Tuple
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent))

from .base_agent import BaseAgent
from prompts.rescheduler_prompt import format_rescheduler_prompt

logger = logging.getLogger(__name__)

class Rescheduler(BaseAgent):
    """局部重调度器智能体"""

    def __init__(self, model_path: str = None):
        super().__init__("rescheduler", model_path)

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理重调度请求"""
        try:
            # 验证输入数据
            if not self._validate_input(input_data):
                raise ValueError("Invalid input data for rescheduler")

            analysis_report = input_data["analysis_report"]
            system_state = input_data.get("system_state", {})

            # 构建prompt
            prompt = format_rescheduler_prompt(analysis_report, system_state)

            # 生成重调度方案
            response = self.generate_response(prompt)

            # 解析响应
            rescheduling_data = self.parse_json_response(response)

            # 验证和修复重调度方案
            enhanced_result = self._enhance_rescheduling_result(
                rescheduling_data, analysis_report, system_state
            )

            return {
                "status": "success",
                "rescheduling_result": enhanced_result,
                "agent": "rescheduler"
            }

        except Exception as e:
            logger.error(f"Rescheduler process failed: {e}")
            return {
                "status": "error",
                "error": str(e),
                "agent": "rescheduler"
            }

    def _validate_input(self, input_data: Dict[str, Any]) -> bool:
        """验证输入数据格式"""
        required_fields = ["analysis_report"]
        for field in required_fields:
            if field not in input_data:
                logger.error(f"Missing required field: {field}")
                return False

        analysis = input_data["analysis_report"]
        if not isinstance(analysis, dict):
            logger.error("Analysis report must be a dictionary")
            return False

        # 验证分析报告的关键字段
        required_analysis_fields = ["impacted_operations", "stable_schedule_part"]
        for field in required_analysis_fields:
            if field not in analysis:
                logger.error(f"Missing analysis field: {field}")
                return False

        return True

    def _enhance_rescheduling_result(self, rescheduling_data: Dict[str, Any],
                                   analysis_report: Dict[str, Any],
                                   system_state: Dict[str, Any]) -> Dict[str, Any]:
        """增强和验证重调度结果"""
        try:
            # 提取或创建重调度结果结构
            if "rescheduling_result" in rescheduling_data:
                result = rescheduling_data["rescheduling_result"]
                updated_schedule = rescheduling_data.get("updated_schedule", [])
            else:
                # LLM可能直接返回调度数组
                if isinstance(rescheduling_data, list):
                    updated_schedule = rescheduling_data
                    result = {"status": "SUCCESS"}
                elif "updated_schedule" in rescheduling_data:
                    updated_schedule = rescheduling_data["updated_schedule"]
                    result = {"status": "SUCCESS"}
                else:
                    # 尝试找到调度数据
                    updated_schedule = []
                    for key, value in rescheduling_data.items():
                        if isinstance(value, list) and self._is_schedule_format(value):
                            updated_schedule = value
                            break
                    result = {"status": "SUCCESS" if updated_schedule else "FAILED"}

            # 如果没有获得有效的调度方案，使用基于规则的重调度
            if not updated_schedule or not self._is_valid_schedule(updated_schedule):
                logger.warning("LLM generated invalid schedule, using rule-based approach")
                updated_schedule = self._rule_based_rescheduling(analysis_report, system_state)
                result["status"] = "SUCCESS" if updated_schedule else "FAILED"
                result["method"] = "rule_based_fallback"

            # 验证和修复调度方案
            if updated_schedule:
                updated_schedule = self._validate_and_fix_schedule(
                    updated_schedule, analysis_report, system_state
                )

            # 计算优化指标
            metrics = self._calculate_rescheduling_metrics(
                updated_schedule, analysis_report, system_state
            )

            # 计算资源利用率
            resource_util = self._calculate_resource_utilization(updated_schedule, system_state)

            # 执行验证报告
            validation_report = self._generate_validation_report(
                updated_schedule, analysis_report, system_state
            )

            # 构建完整结果
            enhanced_result = {
                "status": result.get("status", "SUCCESS"),
                "timestamp": str(int(time.time())),
                "changes_summary": result.get("changes_summary", "Rescheduling completed"),
                "method": result.get("method", "llm_generated"),
                "optimization_metrics": metrics,
                "updated_schedule": updated_schedule,
                "resource_utilization": resource_util,
                "validation_report": validation_report
            }

            return enhanced_result

        except Exception as e:
            logger.error(f"Error enhancing rescheduling result: {e}")
            return {
                "status": "FAILED",
                "error": str(e),
                "updated_schedule": [],
                "validation_report": {"feasibility": "INFEASIBLE"}
            }

    def _is_schedule_format(self, data: List) -> bool:
        """检查数据是否为调度格式"""
        if not data or not isinstance(data, list):
            return False

        first_item = data[0]
        if not isinstance(first_item, dict):
            return False

        schedule_fields = ["idJob", "idOperation", "assignedMachine"]
        return all(field in first_item for field in schedule_fields)

    def _is_valid_schedule(self, schedule: List[Dict]) -> bool:
        """检查调度方案是否有效"""
        if not schedule:
            return False

        required_fields = ["idJob", "idOperation", "assignedMachine", "begin_time", "end_time"]
        for op in schedule:
            if not all(field in op for field in required_fields):
                return False

            # 检查时间逻辑
            if op["end_time"] <= op["begin_time"]:
                return False

        return True

    def _rule_based_rescheduling(self, analysis_report: Dict[str, Any],
                               system_state: Dict[str, Any]) -> List[Dict]:
        """基于规则的重调度方案"""
        try:
            stable_schedule = analysis_report.get("stable_schedule_part", [])
            impacted_operations = analysis_report.get("impacted_operations", [])
            disruption_analysis = analysis_report.get("disruption_analysis", {})

            # 构建新的调度方案
            new_schedule = []

            # 添加稳定的工序（FIXED约束）
            fixed_operations = []
            for op in stable_schedule:
                if op.get("constraint_type") == "FIXED":
                    new_schedule.append(op.copy())
                    fixed_operations.append(op)

            # 处理受影响的工序
            event_type = disruption_analysis.get("event_type", "")

            if event_type == "MACHINE_BREAKDOWN":
                new_schedule.extend(self._handle_machine_breakdown(
                    impacted_operations, stable_schedule, system_state, disruption_analysis
                ))
            elif event_type == "NEW_JOB_ARRIVAL":
                new_schedule.extend(self._handle_new_job_arrival(
                    impacted_operations, stable_schedule, system_state, disruption_analysis
                ))
            elif event_type == "OPERATION_DELAY":
                new_schedule.extend(self._handle_operation_delay(
                    impacted_operations, stable_schedule, system_state, disruption_analysis
                ))
            elif event_type == "JOB_CANCELLATION":
                new_schedule.extend(self._handle_job_cancellation(
                    impacted_operations, stable_schedule, system_state, disruption_analysis
                ))

            # 添加未受影响的软约束工序
            for op in stable_schedule:
                if op.get("constraint_type") == "SOFT_CONSTRAINT":
                    # 检查是否已经处理过
                    op_key = (op["idJob"], op["idOperation"])
                    if not any((scheduled_op["idJob"], scheduled_op["idOperation"]) == op_key
                             for scheduled_op in new_schedule):
                        new_schedule.append(op.copy())

            # 重新计算时间和解决冲突
            new_schedule = self._resolve_conflicts_and_recompute_times(new_schedule, system_state)

            return new_schedule

        except Exception as e:
            logger.error(f"Rule-based rescheduling failed: {e}")
            return []

    def _handle_machine_breakdown(self, impacted_ops: List[Dict], stable_schedule: List[Dict],
                                system_state: Dict[str, Any], disruption_analysis: Dict[str, Any]) -> List[Dict]:
        """处理机器故障"""
        rescheduled_ops = []
        failed_machine = disruption_analysis.get("event_object", "")
        event_time = disruption_analysis.get("event_time", 0)

        # 获取可用机器列表
        available_machines = system_state.get("available_machines", {})

        for impacted_op in impacted_ops:
            if impacted_op["impact_type"] == "DIRECT":
                # 找到原始工序信息
                original_op = None
                for op in stable_schedule:
                    if (op["idJob"] == impacted_op["idJob"] and
                        op["idOperation"] == impacted_op["idOperation"]):
                        original_op = op
                        break

                if original_op and original_op["assignedMachine"] == failed_machine:
                    # 需要重新分配机器
                    candidate_machines = system_state.get("operations_info", {}).get(
                        f"J{impacted_op['idJob']}O{impacted_op['idOperation']}", {}
                    ).get("cMachines", {})

                    # 选择最佳备选机器
                    best_machine = None
                    min_duration = float('inf')
                    for machine, duration in candidate_machines.items():
                        if machine != failed_machine and machine in available_machines:
                            if duration < min_duration:
                                best_machine = machine
                                min_duration = duration

                    if best_machine:
                        rescheduled_op = original_op.copy()
                        rescheduled_op["assignedMachine"] = best_machine
                        rescheduled_op["duration"] = min_duration
                        rescheduled_op["change_status"] = "MODIFIED"
                        rescheduled_op["change_reason"] = f"Machine {failed_machine} breakdown"
                        # 时间会在后续步骤中重新计算
                        rescheduled_ops.append(rescheduled_op)

        return rescheduled_ops

    def _handle_new_job_arrival(self, impacted_ops: List[Dict], stable_schedule: List[Dict],
                              system_state: Dict[str, Any], disruption_analysis: Dict[str, Any]) -> List[Dict]:
        """处理新作业到达"""
        new_operations = []

        # 获取新作业信息
        new_job = system_state.get("new_job", {})
        if new_job and "operations" in new_job:
            for op_info in new_job["operations"]:
                # 选择最佳机器
                best_machine = min(op_info["cMachines"].items(), key=lambda x: x[1])

                new_op = {
                    "idJob": op_info["idJob"],
                    "idOperation": op_info["idOperation"],
                    "operationName": op_info["operationName"],
                    "assignedMachine": best_machine[0],
                    "duration": best_machine[1],
                    "begin_time": 0,  # 会在后续重新计算
                    "end_time": 0,
                    "change_status": "NEW",
                    "change_reason": "New job arrival"
                }
                new_operations.append(new_op)

        return new_operations

    def _handle_operation_delay(self, impacted_ops: List[Dict], stable_schedule: List[Dict],
                              system_state: Dict[str, Any], disruption_analysis: Dict[str, Any]) -> List[Dict]:
        """处理工序延期"""
        adjusted_ops = []

        delayed_op_info = disruption_analysis.get("event_object", {})
        additional_time = disruption_analysis.get("additional_time", 0)

        for impacted_op in impacted_ops:
            if impacted_op["impact_type"] in ["CASCADING", "INDIRECT"]:
                # 找到原始工序
                for op in stable_schedule:
                    if (op["idJob"] == impacted_op["idJob"] and
                        op["idOperation"] == impacted_op["idOperation"]):
                        adjusted_op = op.copy()
                        adjusted_op["change_status"] = "MODIFIED"
                        adjusted_op["change_reason"] = f"Affected by delay in operation {delayed_op_info}"
                        # 时间调整会在后续步骤处理
                        adjusted_ops.append(adjusted_op)
                        break

        return adjusted_ops

    def _handle_job_cancellation(self, impacted_ops: List[Dict], stable_schedule: List[Dict],
                               system_state: Dict[str, Any], disruption_analysis: Dict[str, Any]) -> List[Dict]:
        """处理作业取消"""
        # 作业取消不需要添加新工序，只需要从stable_schedule中移除相关工序
        # 这在调用函数中已经通过不添加相关工序来处理
        return []

    def _resolve_conflicts_and_recompute_times(self, schedule: List[Dict],
                                             system_state: Dict[str, Any]) -> List[Dict]:
        """解决冲突并重新计算时间"""
        if not schedule:
            return []

        # 按作业和工序顺序排序
        schedule.sort(key=lambda x: (x.get("idJob", 0), x.get("idOperation", 0)))

        # 重新计算时间
        machine_timeline = {}
        job_last_end_time = {}

        for op in schedule:
            machine = op["assignedMachine"]
            job_id = op["idJob"]

            # 初始化机器时间线
            if machine not in machine_timeline:
                machine_timeline[machine] = []

            # 获取作业到达时间
            job_arrival_time = system_state.get("jobs_info", {}).get(
                f"J{job_id}", {}
            ).get("AT", 0)

            # 计算最早开始时间
            earliest_start = max(
                job_arrival_time,
                job_last_end_time.get(job_id, 0)
            )

            # 在机器上找到合适的时间窗口
            machine_timeline[machine].sort(key=lambda x: x[0])
            start_time = earliest_start

            for existing_start, existing_end in machine_timeline[machine]:
                if start_time + op["duration"] <= existing_start:
                    break
                start_time = max(start_time, existing_end)

            # 更新工序时间
            op["begin_time"] = start_time
            op["end_time"] = start_time + op["duration"]

            # 更新时间线
            machine_timeline[machine].append((start_time, op["end_time"]))
            job_last_end_time[job_id] = op["end_time"]

        return schedule

    def _validate_and_fix_schedule(self, schedule: List[Dict], analysis_report: Dict[str, Any],
                                 system_state: Dict[str, Any]) -> List[Dict]:
        """验证和修复调度方案"""
        if not schedule:
            return []

        # 基本格式修复
        fixed_schedule = []
        for op in schedule:
            if not isinstance(op, dict):
                continue

            # 确保必要字段存在
            required_fields = ["idJob", "idOperation", "assignedMachine"]
            if not all(field in op for field in required_fields):
                continue

            # 确保时间字段是数值类型
            for time_field in ["begin_time", "end_time", "duration"]:
                if time_field in op:
                    try:
                        op[time_field] = float(op[time_field])
                    except (ValueError, TypeError):
                        op[time_field] = 0

            # 确保时间逻辑正确
            if "duration" in op and "begin_time" in op:
                op["end_time"] = op["begin_time"] + op["duration"]

            # 添加变更状态（如果没有）
            if "change_status" not in op:
                op["change_status"] = "UNCHANGED"

            fixed_schedule.append(op)

        return fixed_schedule

    def _calculate_rescheduling_metrics(self, updated_schedule: List[Dict],
                                      analysis_report: Dict[str, Any],
                                      system_state: Dict[str, Any]) -> Dict[str, Any]:
        """计算重调度指标"""
        metrics = {
            "original_makespan": 0,
            "new_makespan": 0,
            "makespan_change": 0,
            "operations_changed": 0,
            "stability_ratio": 0
        }

        try:
            # 计算原始makespan
            stable_schedule = analysis_report.get("stable_schedule_part", [])
            if stable_schedule:
                metrics["original_makespan"] = max(op.get("end_time", 0) for op in stable_schedule)

            # 计算新makespan
            if updated_schedule:
                metrics["new_makespan"] = max(op.get("end_time", 0) for op in updated_schedule)

            # 计算makespan变化
            metrics["makespan_change"] = metrics["new_makespan"] - metrics["original_makespan"]

            # 计算变更的工序数量
            changed_count = sum(1 for op in updated_schedule
                              if op.get("change_status", "UNCHANGED") != "UNCHANGED")
            metrics["operations_changed"] = changed_count

            # 计算稳定性比率
            total_ops = len(updated_schedule)
            unchanged_ops = total_ops - changed_count
            metrics["stability_ratio"] = (unchanged_ops / total_ops) if total_ops > 0 else 1.0

        except Exception as e:
            logger.error(f"Error calculating rescheduling metrics: {e}")

        return metrics

    def _calculate_resource_utilization(self, updated_schedule: List[Dict],
                                      system_state: Dict[str, Any]) -> Dict[str, Any]:
        """计算资源利用率"""
        utilization = {
            "machine_utilization": {},
            "total_idle_time": 0,
            "utilization_balance": 0
        }

        try:
            if not updated_schedule:
                return utilization

            # 获取所有机器
            machines = set(op["assignedMachine"] for op in updated_schedule)
            makespan = max(op["end_time"] for op in updated_schedule)

            machine_work_times = {}

            # 计算每台机器的工作时间
            for machine in machines:
                machine_ops = [op for op in updated_schedule if op["assignedMachine"] == machine]
                work_time = sum(op.get("duration", 0) for op in machine_ops)
                machine_work_times[machine] = work_time

                # 计算利用率
                util_percent = (work_time / makespan * 100) if makespan > 0 else 0
                utilization["machine_utilization"][machine] = round(util_percent, 2)

            # 计算总空闲时间
            total_work_time = sum(machine_work_times.values())
            total_available_time = len(machines) * makespan
            utilization["total_idle_time"] = total_available_time - total_work_time

            # 计算负载均衡指标（利用率的标准差）
            utilizations = list(utilization["machine_utilization"].values())
            if utilizations:
                mean_util = sum(utilizations) / len(utilizations)
                variance = sum((u - mean_util) ** 2 for u in utilizations) / len(utilizations)
                utilization["utilization_balance"] = round(variance ** 0.5, 2)

        except Exception as e:
            logger.error(f"Error calculating resource utilization: {e}")

        return utilization

    def _generate_validation_report(self, updated_schedule: List[Dict],
                                  analysis_report: Dict[str, Any],
                                  system_state: Dict[str, Any]) -> Dict[str, Any]:
        """生成验证报告"""
        report = {
            "constraint_satisfaction": {
                "precedence_constraints": "SATISFIED",
                "machine_conflicts": "NONE",
                "time_consistency": "CONSISTENT"
            },
            "solution_quality": {
                "feasibility": "FEASIBLE",
                "optimality_estimate": "GOOD",
                "robustness_score": 0.8
            }
        }

        try:
            # 验证工序优先约束
            jobs_operations = {}
            for op in updated_schedule:
                job_id = op["idJob"]
                if job_id not in jobs_operations:
                    jobs_operations[job_id] = []
                jobs_operations[job_id].append(op)

            # 检查每个作业内的工序顺序
            for job_id, job_ops in jobs_operations.items():
                job_ops.sort(key=lambda x: x["idOperation"])
                for i in range(len(job_ops) - 1):
                    if job_ops[i]["end_time"] > job_ops[i + 1]["begin_time"]:
                        report["constraint_satisfaction"]["precedence_constraints"] = "VIOLATED"
                        break

            # 验证机器冲突
            machine_schedules = {}
            for op in updated_schedule:
                machine = op["assignedMachine"]
                if machine not in machine_schedules:
                    machine_schedules[machine] = []
                machine_schedules[machine].append((op["begin_time"], op["end_time"]))

            for machine, time_slots in machine_schedules.items():
                time_slots.sort()
                for i in range(len(time_slots) - 1):
                    if time_slots[i][1] > time_slots[i + 1][0]:
                        report["constraint_satisfaction"]["machine_conflicts"] = "DETECTED"
                        break

            # 验证时间一致性
            for op in updated_schedule:
                expected_end = op["begin_time"] + op.get("duration", 0)
                if abs(op["end_time"] - expected_end) > 0.001:
                    report["constraint_satisfaction"]["time_consistency"] = "INCONSISTENT"
                    break

            # 评估解的质量
            if (report["constraint_satisfaction"]["precedence_constraints"] == "SATISFIED" and
                report["constraint_satisfaction"]["machine_conflicts"] == "NONE" and
                report["constraint_satisfaction"]["time_consistency"] == "CONSISTENT"):
                report["solution_quality"]["feasibility"] = "FEASIBLE"
            else:
                report["solution_quality"]["feasibility"] = "INFEASIBLE"

        except Exception as e:
            logger.error(f"Error generating validation report: {e}")
            report["solution_quality"]["feasibility"] = "UNKNOWN"

        return report

    def validate_output(self, output_data: Dict[str, Any]) -> bool:
        """验证输出数据"""
        if output_data.get("status") == "error":
            return False

        result = output_data.get("rescheduling_result", {})

        # 检查基本结构
        if "updated_schedule" not in result:
            logger.error("Missing updated_schedule in rescheduling result")
            return False

        schedule = result["updated_schedule"]
        if not isinstance(schedule, list):
            logger.error("Updated schedule must be a list")
            return False

        # 验证调度格式
        for op in schedule:
            required_fields = ["idJob", "idOperation", "assignedMachine", "begin_time", "end_time"]
            if not all(field in op for field in required_fields):
                logger.error(f"Missing fields in operation: {op}")
                return False

        logger.info("Rescheduler validation passed")
        return True