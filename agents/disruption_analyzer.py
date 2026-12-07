"""
动态事件分析器智能体
"""
# 导入time模块
import time
import json
import logging
from typing import Dict, Any, List
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent))

from .base_agent import BaseAgent
from prompts.disruption_analyzer_prompt import format_disruption_analyzer_prompt

logger = logging.getLogger(__name__)

class DisruptionAnalyzer(BaseAgent):
    """动态事件分析器智能体"""

    def __init__(self, model_path: str = None):
        super().__init__("disruption_analyzer", model_path)

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理动态事件分析请求"""
        try:
            # 验证输入数据
            if not self._validate_input(input_data):
                raise ValueError("Invalid input data for disruption analyzer")

            current_schedule = input_data["current_schedule"]
            disruption_event = input_data["disruption_event"]

            # 构建prompt
            prompt = format_disruption_analyzer_prompt(current_schedule, disruption_event)

            # 生成分析结果
            response = self.generate_response(prompt)

            # 解析响应
            analysis_data = self.parse_json_response(response)

            # 验证和增强分析结果
            enhanced_analysis = self._enhance_analysis(analysis_data, current_schedule, disruption_event)

            return {
                "status": "success",
                "analysis": enhanced_analysis,
                "agent": "disruption_analyzer"
            }

        except Exception as e:
            logger.error(f"Disruption analyzer process failed: {e}")
            return {
                "status": "error",
                "error": str(e),
                "agent": "disruption_analyzer"
            }

    def _validate_input(self, input_data: Dict[str, Any]) -> bool:
        """验证输入数据格式"""
        required_fields = ["current_schedule", "disruption_event"]
        for field in required_fields:
            if field not in input_data:
                logger.error(f"Missing required field: {field}")
                return False

        # 验证当前调度格式
        schedule = input_data["current_schedule"]
        if not isinstance(schedule, list):
            logger.error("Current schedule must be a list")
            return False

        # 验证事件格式
        event = input_data["disruption_event"]
        required_event_fields = ["event_type", "event_time"]
        for field in required_event_fields:
            if field not in event:
                logger.error(f"Missing event field: {field}")
                return False

        return True

    def _enhance_analysis(self, analysis_data: Dict[str, Any], current_schedule: List[Dict],
                         disruption_event: Dict[str, Any]) -> Dict[str, Any]:
        """增强和验证分析结果"""
        try:
            event_type = disruption_event["event_type"]
            event_time = disruption_event["event_time"]

            # 如果LLM没有生成完整的分析结构，则补充
            if "disruption_analysis" not in analysis_data:
                analysis_data["disruption_analysis"] = {}

            analysis_data["disruption_analysis"].update({
                "event_type": event_type,
                "event_time": event_time,
                "analysis_timestamp": str(int(time.time())),
            })

            # 基于规则增强impacted_operations
            if "impacted_operations" not in analysis_data:
                analysis_data["impacted_operations"] = []

            rule_based_impacts = self._identify_impacts_by_rules(
                current_schedule, disruption_event
            )

            # 合并LLM生成的影响和基于规则的影响
            existing_impacts = {
                (op["idJob"], op["idOperation"]): op
                for op in analysis_data["impacted_operations"]
            }

            for rule_impact in rule_based_impacts:
                key = (rule_impact["idJob"], rule_impact["idOperation"])
                if key not in existing_impacts:
                    analysis_data["impacted_operations"].append(rule_impact)
                else:
                    # 更新影响等级（取更严重的）
                    existing = existing_impacts[key]
                    if self._urgency_level_rank(rule_impact["urgency_level"]) > \
                       self._urgency_level_rank(existing["urgency_level"]):
                        existing["urgency_level"] = rule_impact["urgency_level"]
                        existing["impact_reason"] = rule_impact["impact_reason"]

            # 确定稳定调度部分
            if "stable_schedule_part" not in analysis_data:
                analysis_data["stable_schedule_part"] = []

            impacted_ops_set = {
                (op["idJob"], op["idOperation"])
                for op in analysis_data["impacted_operations"]
            }

            stable_ops = []
            for op in current_schedule:
                op_key = (op["idJob"], op["idOperation"])
                if op_key not in impacted_ops_set:
                    # 检查时间约束
                    constraint_type = "FIXED"
                    if op["end_time"] <= event_time:
                        constraint_type = "FIXED"  # 已完成的工序
                    else:
                        constraint_type = "SOFT_CONSTRAINT"  # 可能需要调整的工序

                    stable_op = op.copy()
                    stable_op["constraint_type"] = constraint_type
                    stable_ops.append(stable_op)

            analysis_data["stable_schedule_part"] = stable_ops

            # 分析受影响的资源
            if "affected_resources" not in analysis_data:
                analysis_data["affected_resources"] = {}

            affected_resources = self._analyze_affected_resources(
                current_schedule, disruption_event, analysis_data["impacted_operations"]
            )
            analysis_data["affected_resources"].update(affected_resources)

            # 生成建议
            if "recommendations" not in analysis_data:
                analysis_data["recommendations"] = {}

            recommendations = self._generate_recommendations(
                disruption_event, analysis_data["impacted_operations"]
            )
            analysis_data["recommendations"].update(recommendations)

            return analysis_data

        except Exception as e:
            logger.error(f"Error enhancing analysis: {e}")
            return analysis_data

    def _identify_impacts_by_rules(self, current_schedule: List[Dict],
                                 disruption_event: Dict[str, Any]) -> List[Dict]:
        """基于规则识别受影响的工序"""
        impacts = []
        event_type = disruption_event["event_type"]
        event_time = disruption_event["event_time"]

        try:
            if event_type == "MACHINE_BREAKDOWN":
                machine_name = disruption_event.get("event_object", "")
                # 找到故障机器上的所有未完成工序
                for op in current_schedule:
                    if (op["assignedMachine"] == machine_name and
                        op["begin_time"] < event_time < op["end_time"]):
                        impacts.append({
                            "idJob": op["idJob"],
                            "idOperation": op["idOperation"],
                            "operationName": op["operationName"],
                            "impact_type": "DIRECT",
                            "impact_reason": f"Operation running on failed machine {machine_name}",
                            "urgency_level": "HIGH"
                        })
                    elif (op["assignedMachine"] == machine_name and
                          op["begin_time"] >= event_time):
                        impacts.append({
                            "idJob": op["idJob"],
                            "idOperation": op["idOperation"],
                            "operationName": op["operationName"],
                            "impact_type": "DIRECT",
                            "impact_reason": f"Operation scheduled on failed machine {machine_name}",
                            "urgency_level": "HIGH"
                        })

            elif event_type == "OPERATION_DELAY":
                delayed_op = disruption_event.get("event_object", {})
                job_id = delayed_op.get("idJob")
                op_id = delayed_op.get("idOperation")

                # 找到延期工序的后续工序
                if job_id and op_id:
                    for op in current_schedule:
                        if (op["idJob"] == job_id and
                            op["idOperation"] > op_id):
                            impacts.append({
                                "idJob": op["idJob"],
                                "idOperation": op["idOperation"],
                                "operationName": op["operationName"],
                                "impact_type": "CASCADING",
                                "impact_reason": f"Subsequent operation affected by delay in O{job_id}{op_id}",
                                "urgency_level": "MEDIUM"
                            })

            elif event_type == "JOB_CANCELLATION":
                cancelled_job_id = disruption_event.get("event_object")
                # 取消作业的所有未开始工序
                for op in current_schedule:
                    if (op["idJob"] == cancelled_job_id and
                        op["begin_time"] >= event_time):
                        impacts.append({
                            "idJob": op["idJob"],
                            "idOperation": op["idOperation"],
                            "operationName": op["operationName"],
                            "impact_type": "DIRECT",
                            "impact_reason": f"Operation belongs to cancelled job {cancelled_job_id}",
                            "urgency_level": "HIGH"
                        })

        except Exception as e:
            logger.error(f"Error in rule-based impact identification: {e}")

        return impacts

    def _urgency_level_rank(self, level: str) -> int:
        """返回紧急等级的数值排名"""
        levels = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
        return levels.get(level.upper(), 1)

    def _analyze_affected_resources(self, current_schedule: List[Dict],
                                  disruption_event: Dict[str, Any],
                                  impacted_operations: List[Dict]) -> Dict[str, Any]:
        """分析受影响的资源"""
        affected_machines = set()
        time_windows = []

        event_type = disruption_event["event_type"]
        event_time = disruption_event["event_time"]

        try:
            # 收集受影响的机器
            for op in impacted_operations:
                # 在当前调度中找到对应的工序
                for scheduled_op in current_schedule:
                    if (scheduled_op["idJob"] == op["idJob"] and
                        scheduled_op["idOperation"] == op["idOperation"]):
                        affected_machines.add(scheduled_op["assignedMachine"])
                        break

            # 机器故障的特殊处理
            if event_type == "MACHINE_BREAKDOWN":
                failed_machine = disruption_event.get("event_object", "")
                if failed_machine:
                    affected_machines.add(failed_machine)
                    recovery_time = disruption_event.get("recovery_time")
                    if recovery_time:
                        time_windows.append({
                            "machine": failed_machine,
                            "blocked_start": event_time,
                            "blocked_end": recovery_time
                        })
                    else:
                        # 如果没有恢复时间，假设机器永久不可用
                        time_windows.append({
                            "machine": failed_machine,
                            "blocked_start": event_time,
                            "blocked_end": float('inf')
                        })

        except Exception as e:
            logger.error(f"Error analyzing affected resources: {e}")

        return {
            "machines": list(affected_machines),
            "time_windows": time_windows
        }

    def _generate_recommendations(self, disruption_event: Dict[str, Any],
                                impacted_operations: List[Dict]) -> Dict[str, Any]:
        """生成重调度建议"""
        event_type = disruption_event["event_type"]

        # 根据影响程度确定优先级
        high_urgency_count = sum(1 for op in impacted_operations if op.get("urgency_level") == "HIGH")

        if high_urgency_count > 0:
            priority = "URGENT"
        elif len(impacted_operations) > 5:
            priority = "NORMAL"
        else:
            priority = "LOW"

        # 根据事件类型生成策略建议
        strategy_map = {
            "MACHINE_BREAKDOWN": "Reassign affected operations to alternative machines and adjust timing",
            "OPERATION_DELAY": "Propagate delay to subsequent operations and optimize machine allocation",
            "NEW_JOB_ARRIVAL": "Find optimal insertion points to minimize makespan increase",
            "JOB_CANCELLATION": "Remove cancelled operations and compact remaining schedule"
        }

        suggested_strategy = strategy_map.get(event_type, "Analyze dependencies and minimize disruption")

        # 识别关键约束
        critical_constraints = []
        if event_type == "MACHINE_BREAKDOWN":
            critical_constraints.append("Machine capacity constraint")
            critical_constraints.append("Operation precedence constraint")
        elif event_type == "OPERATION_DELAY":
            critical_constraints.append("Operation precedence constraint")
            critical_constraints.append("Job deadline constraint")

        return {
            "reschedule_priority": priority,
            "suggested_strategy": suggested_strategy,
            "critical_constraints": critical_constraints
        }

    def validate_output(self, output_data: Dict[str, Any]) -> bool:
        """验证输出数据"""
        if output_data.get("status") == "error":
            return False

        analysis = output_data.get("analysis", {})

        # 检查必要的分析组件
        required_sections = ["disruption_analysis", "impacted_operations", "stable_schedule_part"]
        for section in required_sections:
            if section not in analysis:
                logger.error(f"Missing analysis section: {section}")
                return False

        # 验证impacted_operations格式
        for op in analysis.get("impacted_operations", []):
            required_fields = ["idJob", "idOperation", "impact_type", "urgency_level"]
            if not all(field in op for field in required_fields):
                logger.error(f"Missing fields in impacted operation: {op}")
                return False

        logger.info("Disruption analysis validation passed")
        return True


