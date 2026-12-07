"""
Convert preference dataset (prompt + responses + ranking) to DPO pairs JSONL.

Input schema (per record):
  {
    "prompt": str,
    "responses": List[Any],  # candidate outputs (JSON structures or strings)
    "ranking": List[int]     # same length as responses; 0 is best (preferred)
  }

Output schema (per line):
  {"prompt": str, "chosen": str, "rejected": str}

Usage:
  python -m data_generation.convert_to_dpo \
      --input data_jsons/preference_dataset.json \
      --output data_generation/dpo_pairs.jsonl \
      [--pairing top1_vs_all] [--max-rejected -1] \
      [--align-sft-prompt]

Notes:
  - If responses are structured (dict/list), they are serialized with json.dumps.
  - By default, pairs are generated as top-1 (ranking==0) vs all others.
  - Use --align-sft-prompt to reconstruct prompts with SFT-style formatting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

# Add parent directory to path to import agent_templates
sys.path.append(str(Path(__file__).parent.parent))
from data_generation.schemas import AgentRole
from data_generation.agent_templates import get_agent_config


def _to_text(x: Any) -> str:
    """Serialize a candidate response to string for DPOTrainer.

    - Dict/List -> compact JSON string (ensure_ascii=False)
    - Others    -> str(x)
    """
    if isinstance(x, (dict, list)):
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"))
    return str(x)


def _extract_problem_instance(prompt: str) -> Dict[str, Any] | None:
    """Extract problem instance JSON from simplified prompt.

    The simplified prompt contains "问题实例：{...}" with the JSON structure.
    This function extracts that JSON structure.
    """
    import re

    # Try to find the JSON structure after "问题实例："
    match = re.search(r'问题实例：\s*(\{[\s\S]*?\})\s*请生成', prompt, re.DOTALL)
    if match:
        try:
            json_str = match.group(1).strip()
            return json.loads(json_str)
        except json.JSONDecodeError:
            pass

    return None


def _build_full_prompt(problem_instance: Dict[str, Any], role: AgentRole = AgentRole.SCHEDULER) -> str:
    """Build full SFT-style prompt from problem instance.

    Args:
        problem_instance: Dict containing jobs, machines, etc.
        role: Agent role (default: SCHEDULER)

    Returns:
        Full prompt string matching SFT format
    """
    config = get_agent_config(role)

    # Build the comprehensive prompt similar to SFT format
    prompt_parts = [
        "# 角色定义",
        "你是一个专业的动态柔性车间调度优化专家，专门负责为DFJSP问题生成全局最优的初始调度方案。",
        "",
        "# 任务描述",
        "基于给定的作业、工序和机器信息，生成一个完整的调度方案，目标是最小化最大完工时间(Makespan)。",
        "",
        "# 输入信息",
        json.dumps(problem_instance, ensure_ascii=False, indent=2),
        "",
        "# 约束条件",
        "1. **工序约束**：同一作业内的工序必须按照operation_list的顺序执行，前一个工序完成后才能开始下一个工序",
        "2. **机器约束**：每台机器在同一时间只能处理一个工序",
        "3. **候选机器约束**：每个工序只能分配给其cMachines中列出的候选机器",
        "4. **时间约束**：工序的开始时间必须 >= 作业到达时间(AT)",
        "5. **无抢占约束**：工序一旦开始就不能被中断",
        "",
        "# 优化目标",
        "最小化所有作业的最大完工时间：Makespan = max(所有工序的end_time)",
        "",
        "# 调度策略建议",
        "1. **负载均衡**：尽量平衡各机器的工作负载",
        "2. **关键路径优化**：识别并优先调度关键路径上的工序",
        "3. **机器选择策略**：为每个工序选择处理时间最短的候选机器",
        "4. **紧凑调度**：尽量减少机器空闲时间和工序等待时间",
        "",
        "# 输出格式",
        "请严格按照以下JSON格式输出调度方案，每个工序一个对象：",
        "",
        "```json",
        "[",
        "  {",
        "    \"idJob\": 作业ID,",
        "    \"idOperation\": 工序ID,",
        "    \"operationName\": \"工序名称\",",
        "    \"assignedMachine\": \"分配的机器名称\",",
        "    \"begin_time\": 开始时间,",
        "    \"end_time\": 结束时间,",
        "    \"duration\": 持续时间",
        "  }",
        "]",
        "```",
        "",
        "# 质量检查",
        "生成方案后，请验证：",
        "1. 所有工序都已分配机器且在候选机器范围内",
        "2. 同一作业内工序时间顺序正确",
        "3. 没有机器时间冲突",
        "4. 计算并报告最终的Makespan值",
        "",
        "请基于以上要求生成最优调度方案：",
    ]

    return "\n".join(prompt_parts)


def build_pairs_from_record(
    record: Dict[str, Any],
    pairing: str = "top1_vs_all",
    max_rejected: int = -1,
    align_sft_prompt: bool = False,
) -> Iterable[Dict[str, str]]:
    """Yield DPO pairs from one preference record.

    Args:
      record: preference item with keys prompt/responses/ranking
      pairing: pairing strategy (currently supports 'top1_vs_all')
      max_rejected: cap number of rejected paired with top-1 (-1 means no cap)
      align_sft_prompt: if True, reconstruct prompt to match SFT format
    """
    prompt = record.get("prompt")
    responses = record.get("responses")
    ranking = record.get("ranking")

    if not isinstance(prompt, str) or not isinstance(responses, list):
        return []

    n = len(responses)
    if n < 2:
        return []

    # If align_sft_prompt is enabled, reconstruct the prompt
    if align_sft_prompt:
        problem_instance = _extract_problem_instance(prompt)
        if problem_instance:
            prompt = _build_full_prompt(problem_instance, role=AgentRole.SCHEDULER)
        else:
            print(f"Warning: Could not extract problem instance from prompt, using original")

    # Determine order by ranking if valid; otherwise assume given order is best->worst
    order: List[int]
    if isinstance(ranking, list) and len(ranking) == n:
        try:
            # ranking[i] is rank of responses[i]; lower is better
            order = sorted(range(n), key=lambda i: ranking[i])
        except Exception:
            order = list(range(n))
    else:
        order = list(range(n))

    # Pairing strategy: top-1 vs all others
    if pairing == "top1_vs_all":
        best_idx = order[0]
        others = order[1:]
        if max_rejected > 0:
            others = others[:max_rejected]
        chosen_text = _to_text(responses[best_idx])
        for j in others:
            rejected_text = _to_text(responses[j])
            yield {
                "prompt": prompt,
                "chosen": chosen_text,
                "rejected": rejected_text,
            }
    else:
        raise ValueError(f"Unsupported pairing strategy: {pairing}")


def convert(
    input_path: Path,
    output_path: Path,
    pairing: str = "top1_vs_all",
    max_rejected: int = -1,
    limit: int | None = None,
    align_sft_prompt: bool = False,
) -> Tuple[int, int]:
    """Convert preference dataset to DPO JSONL pairs.

    Returns: (num_records_read, num_pairs_written)
    """
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Input file must be a JSON array of records")

    count_records = 0
    count_pairs = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for record in data:
            count_records += 1
            for pair in build_pairs_from_record(
                record,
                pairing=pairing,
                max_rejected=max_rejected,
                align_sft_prompt=align_sft_prompt
            ):
                out.write(json.dumps(pair, ensure_ascii=False) + "\n")
                count_pairs += 1
            if limit is not None and count_records >= limit:
                break

    return count_records, count_pairs


def main():
    parser = argparse.ArgumentParser(description="Convert preference dataset to DPO pairs JSONL")
    parser.add_argument(
        "--input",
        type=str,
        default="/home/yunliu/Code/5/dfjsp-llm/data_jsons/preference_dataset.json",
        help="Input preference JSON file (array)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path("data_generation") / "dpo_pairs.jsonl"),
        help="Output JSONL path for DPO pairs",
    )
    parser.add_argument(
        "--pairing",
        type=str,
        default="top1_vs_all",
        choices=["top1_vs_all"],
        help="Pairing strategy",
    )
    parser.add_argument(
        "--max-rejected",
        type=int,
        default=-1,
        help="Max number of rejected paired with top-1 per record (-1 for all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional: only process first N records (for quick tests)",
    )
    parser.add_argument(
        "--align-sft-prompt",
        action="store_true",
        help="Reconstruct prompts to match SFT format (detailed role, constraints, etc.)",
    )

    args = parser.parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"Converting preference dataset to DPO pairs...")
    print(f"  Input: {input_path}")
    print(f"  Output: {output_path}")
    print(f"  Align SFT prompt: {args.align_sft_prompt}")

    recs, pairs = convert(
        input_path=input_path,
        output_path=output_path,
        pairing=args.pairing,
        max_rejected=args.max_rejected,
        limit=args.limit,
        align_sft_prompt=args.align_sft_prompt,
    )

    print(f"\nConversion complete!")
    print(f"  Converted {recs} records -> {pairs} DPO pairs")
    print(f"  Saved to: {output_path}")


if __name__ == "__main__":
    main()