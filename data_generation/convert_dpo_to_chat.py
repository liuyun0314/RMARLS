"""
Convert DPO pairs (prompt/chosen/rejected as plain strings) into chat-format pairs
for Swift/qwen2.5 templates.

Input  JSONL lines:
    {"prompt": "...", "chosen": "...", "rejected": "..."}

Output JSONL lines:
    {
      "chosen": {"messages": [...], "tools": []},
      "rejected": {"messages": [...], "tools": []}
    }
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def convert(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            prompt = obj.get("prompt")
            chosen = obj.get("chosen")
            rejected = obj.get("rejected")
            if not prompt or not chosen or not rejected:
                continue
            # out = {
            #     "chosen": {
            #         "messages": [
            #             {"role": "user", "content": prompt},
            #             {"role": "assistant", "content": chosen},
            #         ],
            #         "tools": [],
            #     },
            #     "rejected": {
            #         "messages": [
            #             {"role": "user", "content": prompt},
            #             {"role": "assistant", "content": rejected},
            #         ],
            #         "tools": [],
            #     },
            # }
            out = {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": chosen},
                ],
                "rejected_messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": rejected},
                ],
                "tools": [],
            }

            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            kept += 1
    print(f"[convert] kept {kept} rows -> {dst}")
    return kept


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert DPO pairs to chat-format JSONL")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "dpo_constraint_pairs2.jsonl",
        help="Input DPO JSONL (prompt/chosen/rejected strings)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data_generation" / "dpo_constraint_pairs_chat2.jsonl",
        help="Output JSONL (chat messages)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()
