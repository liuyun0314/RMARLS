"""
三个智能体的 format_spec 和输出模板定义
定义每个智能体的任务描述、输出格式规范和示例
"""

from typing import Dict, Any
from data_generation.schemas import AgentRole


# ==================== Format Specifications ====================
FORMAT_SPEC_SCHEDULER = """你必须严格输出有效的 JSON 对象，不得包含任何其他文字、解释或 markdown 标记。

# 输出格式：
# {
#   "schedule": [
#     {
#       "J": "J1",
#       "O": 1,
#       "M": "M1",
#       "ST": 0,
#       "ET": 10
#     },
#     ...
#   ],
#   "makespan": <数值>
# }
# 
# 要求：
# - schedule: 完整的调度方案列表，每个操作包含作业ID、操作ID、机器ID、开始时间和结束时间
# - makespan: 总完工时间（所有操作的最大结束时间）
# - 必须满足工序约束和机器容量约束
# - 输出必须是合法的 JSON，不包含注释或其他内容"""


FORMAT_SPEC_SCHEDULER = """你必须严格输出有效的 JSON 对象，不得包含任何其他文字、解释或 markdown 标记。

输出格式：
{
  "schedule": [
    {
      "job_id": "J1",
      "operation_id": 1,
      "machine_id": "M1",
      "start_time": 0,
      "end_time": 10
    },
    ...
  ],
  "makespan": <数值>
}

要求：
- schedule: 完整的调度方案列表，每个操作包含作业ID、操作ID、机器ID、开始时间和结束时间
- makespan: 总完工时间（所有操作的最大结束时间）
- 必须满足工序约束和机器容量约束
- 输出必须是合法的 JSON，不包含注释或其他内容"""

FORMAT_SPEC_ANALYZER = """你必须输出严格的 JSON 对象，不得包含任何其他文字、解释或 markdown 标记。

输出格式：
{
  "impacted_operations": [
    {
      "job_id": "J1",
      "operation_id": 1,
      "reason": "机器故障导致无法执行",
      "impact_type": "blocked"
    },
    ...
  ]
}

要求：
- impacted_operations: 受动态事件影响的操作列表，包含job_id、operation_id、reason和impact_type
- reason: 描述该操作受影响的原因
- impact_type 可选值: blocked（阻塞）, delayed（延迟）, cascade（级联影响）
- 输出必须是合法的 JSON，不包含注释或其他内容"""

FORMAT_SPEC_RESCHEDULER = """你必须输出严格的 JSON 对象，不得包含任何其他文字、解释或 markdown 标记。

输出格式：
{
  "schedule": [
    {
      "job_id": "J1",
      "operation_id": 1,
      "machine_id": "M1",
      "start_time": 15,
      "end_time": 25
    },
    ...
  ],
  "makespan": <数值>
}

要求：
- schedule: 重调度后的完整方案（包含稳定部分+重调度部分）
- makespan: 更新后的总完工时间
- 必须保持稳定部分不变
- 只对受影响部分进行优化
- 输出必须是合法的 JSON，不包含注释或其他内容"""


# ==================== Instruction Templates ====================

INSTRUCTION_TEMPLATE_SCHEDULER = """你是一个调度智能体（Scheduler），负责为动态柔性车间调度问题生成初始调度方案。

任务目标：
根据给定的作业集、机器集及其约束条件，生成一个可行的调度方案，使得总完工时间（makespan）最小化。

输入说明：
- jobs: 作业列表，每个作业包含多个工序操作
-operations: 工序列表，每个作业都有一个工序列表
- machines: 机器列表及其加工能力
- constraints: 工序约束（顺序、前置条件等）

输出要求：
按照指定的 JSON 格式输出完整的调度方案和 makespan。"""

INSTRUCTION_TEMPLATE_ANALYZER = """你是一个干扰分析智能体（Analyzer），负责分析动态事件对当前调度方案的影响。

任务目标：
识别哪些操作受到动态事件的影响，并确定哪些部分可以保持稳定。

支持的动态事件类型：
1. machine_failure（机器故障）：机器在某个时间点发生故障，无法继续加工
   - 包含字段：type, machine_id, time, duration（修复时间）
2. new_job_arrival（新工作到达）：新的作业在任意时间点到达，需要插入调度
   - 包含字段：type, time, new_job（包含 idJob, jobName, operations, AT, due_date, weight）
   - new_job.operations 为操作列表，每个操作包含：idJob, idOperation, operationName, cMachines

输入说明：
- current_schedule: 当前正在执行的调度方案
- disruption_event: 动态事件描述（类型、涉及资源、时间等）
- jobs: 作业信息
- machines: 机器信息

输出要求：
按照指定的 JSON 格式输出受影响的操作列表和稳定的调度部分。"""

INSTRUCTION_TEMPLATE_RESCHEDULER = """你是一个重调度智能体（Rescheduler），负责对受影响的部分执行局部优化。

任务目标：
在保持稳定部分不变的前提下，对受影响的操作进行重新调度，生成更新后的完整方案，最小化新的 makespan。

输入说明：
- stable_schedule_part: 不受影响、需要保持的调度部分
- impacted_operations: 需要重新调度的操作列表
- jobs: 作业信息
- machines: 机器信息（考虑动态事件后的可用状态）
- current_time: 当前时间点

输出要求：
按照指定的 JSON 格式输出重调度后的完整方案和新的 makespan。"""


# ==================== Agent Configuration ====================

AGENT_CONFIGS = {
    AgentRole.SCHEDULER: {
        "system_prefix": "<|role:scheduler|>",
        "instruction": INSTRUCTION_TEMPLATE_SCHEDULER,
        "format_spec": FORMAT_SPEC_SCHEDULER,
        "output_schema": {
            "schedule": [
                {
                    "job_id": "string",
                    "operation_id": "number",
                    "machine_id": "string",
                    "start_time": "number",
                    "end_time": "number"
                }
            ],
            "makespan": "number"
        }
    },
    AgentRole.ANALYZER: {
        "system_prefix": "<|role:analyzer|>",
        "instruction": INSTRUCTION_TEMPLATE_ANALYZER,
        "format_spec": FORMAT_SPEC_ANALYZER,
        "output_schema": {
            "impacted_operations": [
                {
                    "job_id": "string",
                    "operation_id": "number",
                    "reason": "string",
                    "impact_type": "string"
                }
            ]
        }
    },
    AgentRole.RESCHEDULER: {
        "system_prefix": "<|role:rescheduler|>",
        "instruction": INSTRUCTION_TEMPLATE_RESCHEDULER,
        "format_spec": FORMAT_SPEC_RESCHEDULER,
        "output_schema": {
            "schedule": [
                {
                    # "J": "string",
                    # "O": "number",
                    # "M": "string",
                    # "ST": "number",
                    # "ET": "number"
                    "job_id": "string",
                    "operation_id": "number",
                    "machine_id": "string",
                    "start_time": "number",
                    "end_time": "number"
                }
            ],
            "makespan": "number"
        }
    }
}


def get_agent_config(role: AgentRole) -> Dict[str, Any]:
    """获取指定角色的配置"""
    return AGENT_CONFIGS[role]


def build_prompt(role: AgentRole, input_instance: Dict[str, Any]) -> str:
    """
    构建完整的 prompt

    Args:
        role: 智能体角色
        input_instance: 任务输入实例

    Returns:
        完整的提示词字符串
    """
    config = get_agent_config(role)

    prompt_parts = [
        config["instruction"],
        "\n\n## 输入数据",
        "```json",
        str(input_instance),
        "```",
        "\n\n## 输出格式要求",
        config["format_spec"]
    ]

    return "\n".join(prompt_parts)


# ==================== Example Outputs ====================

EXAMPLE_OUTPUT_SCHEDULER = {
    "schedule": [
        {
            "job_id": "J1",
            "operation_id": 1,
            "machine_id": "M1",
            "start_time": 0,
            "end_time": 10
        },
        {
            "job_id": "J1",
            "operation_id": 2,
            "machine_id": "M2",
            "start_time": 10,
            "end_time": 25
        },
        {
            "job_id": "J2",
            "operation_id": 1,
            "machine_id": "M1",
            "start_time": 10,
            "end_time": 20
        },
        {
            "job_id": "J2",
            "operation_id": 2,
            "machine_id": "M3",
            "start_time": 20,
            "end_time": 30
        }
    ],
    "makespan": 30
}

EXAMPLE_OUTPUT_ANALYZER = {
    "impacted_operations": [
        {
            "job_id": "J1",
            "operation_id": 1,
            "reason": "机器 M1 发生故障，无法在预定时间执行",
            "impact_type": "blocked"
        },
        {
            "job_id": "J2",
            "operation_id": 1,
            "reason": "依赖于 J1_1 的完成，产生级联延迟",
            "impact_type": "cascade"
        }
    ]
}

EXAMPLE_OUTPUT_RESCHEDULER = {
    "schedule": [
        {
            "job_id": "J1",
            "operation_id": 1,
            "machine_id": "M3",
            "start_time": 0,
            "end_time": 10
        },
        {
            "job_id": "J1",
            "operation_id": 2,
            "machine_id": "M2",
            "start_time": 10,
            "end_time": 30
        },
        {
            "job_id": "J2",
            "operation_id": 1,
            "machine_id": "M2",
            "start_time": 0,
            "end_time": 10
        },
        {
            "job_id": "J2",
            "operation_id": 2,
            "machine_id": "M3",
            "start_time": 10,
            "end_time": 18
        }
    ],
    "makespan": 30
}


if __name__ == "__main__":
    import json

    print("=== Agent Templates Module ===\n")

    # 测试每个角色的配置
    for role in [AgentRole.SCHEDULER, AgentRole.ANALYZER, AgentRole.RESCHEDULER]:
        print(f"\n[{role.value.upper()}]")
        config = get_agent_config(role)
        print(f"System Prefix: {config['system_prefix']}")
        print(f"\nInstruction Preview:")
        print(config['instruction'][:200] + "...")
        print(f"\nFormat Spec Preview:")
        print(config['format_spec'][:200] + "...")

    # 测试 prompt 构建
    print("\n\n=== Prompt Building Test ===")
    test_input = {
        "jobs": [{"id": "J1", "operations": []}],
        "machines": [{"id": "M1"}]
    }
    prompt = build_prompt(AgentRole.SCHEDULER, test_input)
    print(f"\nPrompt Length: {len(prompt)} characters")
    print(f"Preview:\n{prompt[:300]}...")