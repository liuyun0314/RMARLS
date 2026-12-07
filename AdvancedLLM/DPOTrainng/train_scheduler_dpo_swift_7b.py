"""
Train scheduler DPO data with ms-swift.

The input dataset is expected to be JSONL with prompt/chosen/rejected fields:
{"prompt": "...", "chosen": "...", "rejected": "..."}

This launcher follows the SFT training script style:
- validates and optionally cleans the dataset before training
- saves the exact dataset used for training under output_dir/training_data
- calls `swift rlhf --rlhf_type dpo`
- exports trainer_state metrics to CSV and plots curves after training
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    raw_dataset = script_dir / "dpo_pairs_rl_makespan.jsonl"
    clean_dataset = script_dir / "dpo_pairs_rl_makespan.clean.jsonl"
    default_dataset = clean_dataset if clean_dataset.exists() else raw_dataset
    default_output = Path.cwd() / "output" / "scheduler_dpo_swift_7b"

    parser = argparse.ArgumentParser(
        description="DPO training script for scheduler prompt/chosen/rejected JSONL using ms-swift."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=str(default_dataset),
        help="Path to DPO JSONL with prompt/chosen/rejected fields.",
    )
    parser.add_argument(
        "--auto-clean-invalid-jsonl",
        action="store_true",
        help="If invalid JSONL rows are found, generate a cleaned dataset and train with it.",
    )
    parser.add_argument(
        "--cleaned-dataset-path",
        type=str,
        default=None,
        help="Optional output path for cleaned DPO JSONL.",
    )
    parser.add_argument(
        "--save-training-data-copy",
        dest="save_training_data_copy",
        action="store_true",
        default=True,
        help="Save the final dataset used for training under output_dir/training_data.",
    )
    parser.add_argument(
        "--no-save-training-data-copy",
        dest="save_training_data_copy",
        action="store_false",
        help="Do not copy the training dataset into output_dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(default_output),
        help="Directory to save checkpoints, logs, copied data, and curves.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="/data/llm/yunliu/Qwen2.5-7B-Instruct/",
        help="SFT model path, LoRA adapter path, or base model id for DPO.",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        type=str,
        default="1,2",
        help="Optional CUDA_VISIBLE_DEVICES, e.g. '0' or '0,1'.",
    )
    parser.add_argument(
        "--train-type",
        type=str,
        choices=["lora", "full"],
        default="lora",
        help="DPO finetune type.",
    )
    parser.add_argument(
        "--swift-train-arg",
        type=str,
        choices=["auto", "train_type", "tuner_type"],
        default="auto",
        help="ms-swift train arg name. auto chooses by swift major version.",
    )
    parser.add_argument(
        "--swift-bin",
        type=str,
        default="/home/yunliu/myenv/bin/swift" if os.name != "nt" else None,
        help="Optional explicit swift executable path.",
    )
    parser.add_argument(
        "--retry-alt-train-arg",
        action="store_true",
        default=False,
        help="Retry once with alternate train-arg name on swift failure.",
    )
    parser.add_argument(
        "--swift-launch-method",
        type=str,
        choices=["auto", "direct", "shell"],
        default="auto",
        help=(
            "How to launch swift. auto uses shell under PyCharm Debug to avoid "
            "pydevd.py being injected into swift CLI arguments."
        ),
    )
    parser.add_argument(
        "--auto-set-cuda-home",
        dest="auto_set_cuda_home",
        action="store_true",
        default=True,
        help="Try to infer CUDA_HOME automatically when it is missing.",
    )
    parser.add_argument(
        "--no-auto-set-cuda-home",
        dest="auto_set_cuda_home",
        action="store_false",
        help="Disable CUDA_HOME auto-detection.",
    )
    parser.add_argument(
        "--allow-deepspeed-stub",
        dest="allow_deepspeed_stub",
        action="store_true",
        default=True,
        help="Inject a minimal deepspeed stub if deepspeed import is broken and no real deepspeed is required.",
    )
    parser.add_argument(
        "--no-allow-deepspeed-stub",
        dest="allow_deepspeed_stub",
        action="store_false",
        help="Disable deepspeed stub fallback.",
    )

    parser.add_argument("--num-train-epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--max-prompt-length",
        type=int,
        default=None,
        help=(
            "Optional max prompt length. Not forwarded by default because some "
            "ms-swift rlhf versions do not support --max_prompt_length."
        ),
    )
    parser.add_argument("--truncation-strategy", type=str, choices=["delete", "left", "right"], default="right")
    parser.add_argument("--split-dataset-ratio", type=float, default=0.0)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-num-proc", type=int, default=4)
    parser.add_argument("--dataloader-num-workers", type=int, default=0 if os.name == "nt" else 1)
    parser.add_argument("--torch-dtype", type=str, choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Optional DPO beta. Not forwarded unless set because some swift versions do not expose it.",
    )
    parser.add_argument(
        "--loss-type",
        type=str,
        choices=["sigmoid", "hinge", "ipo", "kto_pair"],
        default=None,
        help="Optional DPO loss type. Not forwarded unless set because some swift versions do not expose it.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_true",
        default=True,
        help="Enable gradient checkpointing.",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        help="Disable gradient checkpointing.",
    )
    parser.add_argument(
        "--deepspeed",
        type=str,
        default=None,
        help="DeepSpeed config, e.g. zero2/zero3 or config path.",
    )
    parser.add_argument(
        "--pass-optional-rlhf-args",
        action="store_true",
        default=False,
        help=(
            "Forward optional rlhf args such as --max_prompt_length, --beta, "
            "--loss_type, --truncation_strategy, and --gradient_checkpointing. "
            "Keep this off for older ms-swift versions."
        ),
    )
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", nargs="+", default=["all-linear"])
    parser.add_argument("--dry-run", action="store_true", help="Only print command, do not execute training.")
    parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="Extra args forwarded to `swift rlhf` after `--`.",
    )
    return parser.parse_args()


def _swift_entry(swift_bin: Optional[str] = None) -> List[str]:
    if swift_bin:
        p = Path(swift_bin).expanduser()
        if p.exists() and p.is_file():
            return [str(p)]

    exe = shutil.which("swift")
    if exe:
        return [exe]

    py_dir = Path(sys.executable).parent
    candidates = [py_dir / "Scripts" / "swift.exe"] if os.name == "nt" else [py_dir / "swift"]
    for cand in candidates:
        if cand.exists():
            return [str(cand)]

    raise FileNotFoundError("swift CLI not found. Install it with: pip install ms-swift -U")


def _format_cmd(cmd: List[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(cmd)
    return shlex.join(cmd)


def _detect_swift_major_version() -> int | None:
    try:
        import swift  # type: ignore
    except Exception:
        return None
    ver = str(getattr(swift, "__version__", "")).strip()
    m = re.match(r"^(\d+)", ver)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def _resolve_train_type_flag(train_arg_mode: str) -> str:
    if train_arg_mode == "train_type":
        return "--train_type"
    if train_arg_mode == "tuner_type":
        return "--tuner_type"
    major = _detect_swift_major_version()
    if major is not None:
        return "--tuner_type" if major >= 4 else "--train_type"
    return "--train_type"


def _quick_validate_dpo_dataset(dataset_path: Path) -> Dict[str, object]:
    total = 0
    valid = 0
    invalid = 0
    first_bad_line: Optional[int] = None
    first_bad_reason: Optional[str] = None

    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            total += 1
            s = line.strip()
            if not s:
                invalid += 1
                if first_bad_line is None:
                    first_bad_line = total
                    first_bad_reason = "empty line"
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as e:
                invalid += 1
                if first_bad_line is None:
                    first_bad_line = total
                    first_bad_reason = f"JSONDecodeError: {e}"
                continue

            prompt = rec.get("prompt", "")
            chosen = rec.get("chosen", "")
            rejected = rec.get("rejected", "")
            if all(isinstance(x, str) and x for x in (prompt, chosen, rejected)):
                valid += 1
            else:
                invalid += 1
                if first_bad_line is None:
                    first_bad_line = total
                    first_bad_reason = "missing/empty prompt, chosen, or rejected"

    return {
        "total": total,
        "valid": valid,
        "invalid": invalid,
        "first_bad_line": first_bad_line,
        "first_bad_reason": first_bad_reason,
    }


def _write_clean_dpo_jsonl(src_path: Path, dst_path: Path) -> Dict[str, int]:
    total = 0
    kept = 0
    dropped = 0
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with src_path.open("r", encoding="utf-8") as rf, dst_path.open("w", encoding="utf-8") as wf:
        for line in rf:
            total += 1
            s = line.strip()
            if not s:
                dropped += 1
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                dropped += 1
                continue
            prompt = rec.get("prompt", "")
            chosen = rec.get("chosen", "")
            rejected = rec.get("rejected", "")
            if not all(isinstance(x, str) and x for x in (prompt, chosen, rejected)):
                dropped += 1
                continue
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

    return {"total": total, "kept": kept, "dropped": dropped}


def _write_swift_chat_dpo_jsonl(src_path: Path, dst_path: Path) -> Dict[str, int]:
    """
    Convert plain DPO rows into ms-swift RLHF chat-DPO rows.

    Some ms-swift versions do not consume {"prompt", "chosen", "rejected"}
    directly for RLHF and end up with inputs.rejected=None. The chat format
    below is the format used by the existing dfjsp-llm Swift DPO utilities.
    """
    total = 0
    kept = 0
    dropped = 0
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with src_path.open("r", encoding="utf-8") as rf, dst_path.open("w", encoding="utf-8") as wf:
        for line in rf:
            total += 1
            s = line.strip()
            if not s:
                dropped += 1
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                dropped += 1
                continue

            if isinstance(rec.get("messages"), list) and isinstance(rec.get("rejected_messages"), list):
                out = {
                    "messages": rec["messages"],
                    "rejected_messages": rec["rejected_messages"],
                    "tools": rec.get("tools") or [],
                }
            else:
                prompt = rec.get("prompt", "")
                chosen = rec.get("chosen", "")
                rejected = rec.get("rejected", "")
                if not all(isinstance(x, str) and x for x in (prompt, chosen, rejected)):
                    dropped += 1
                    continue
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

            wf.write(json.dumps(out, ensure_ascii=False) + "\n")
            kept += 1

    return {"total": total, "kept": kept, "dropped": dropped}


def _save_dataset_snapshot(dataset_path: Path, output_dir: Path, stats: Dict[str, object]) -> Tuple[Path, Path]:
    data_dir = output_dir / "training_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dst = data_dir / dataset_path.name
    if dataset_path.resolve() != dst.resolve():
        shutil.copy2(dataset_path, dst)

    stats_path = data_dir / "dataset_stats.json"
    payload = dict(stats)
    payload["source_dataset"] = str(dataset_path)
    payload["saved_dataset"] = str(dst)
    stats_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return dst, stats_path


def _build_run_env(swift_cmd: List[str]) -> Dict[str, str]:
    env = os.environ.copy()
    try:
        swift_dir = str(Path(swift_cmd[0]).resolve().parent)
        path_now = env.get("PATH", "")
        if swift_dir and swift_dir not in path_now.split(os.pathsep):
            env["PATH"] = swift_dir + os.pathsep + path_now
    except Exception:
        pass
    return env


def _guess_cuda_home() -> Optional[Path]:
    nvcc = shutil.which("nvcc")
    if nvcc:
        p = Path(nvcc).resolve()
        if p.parent.name == "bin":
            candidate = p.parent.parent
            if candidate.exists():
                return candidate

    common = [Path("/usr/local/cuda")]
    common.extend(sorted(Path("/usr/local").glob("cuda-*"), reverse=True))
    for c in common:
        if c.exists():
            return c
    return None


def _ensure_cuda_home(env: Dict[str, str], auto_set_cuda_home: bool) -> None:
    if not auto_set_cuda_home or os.name == "nt":
        return
    cuda_home = env.get("CUDA_HOME")
    if cuda_home and Path(cuda_home).exists():
        return
    guessed = _guess_cuda_home()
    if not guessed:
        return

    env["CUDA_HOME"] = str(guessed)
    cuda_bin = str(guessed / "bin")
    cuda_lib64 = str(guessed / "lib64")
    path_now = env.get("PATH", "")
    if cuda_bin not in path_now.split(os.pathsep):
        env["PATH"] = cuda_bin + os.pathsep + path_now
    ld_now = env.get("LD_LIBRARY_PATH", "")
    if cuda_lib64 not in ld_now.split(os.pathsep):
        env["LD_LIBRARY_PATH"] = cuda_lib64 + (os.pathsep + ld_now if ld_now else "")
    print(f"[ENV] CUDA_HOME auto-set to: {env['CUDA_HOME']}")


def _deepspeed_import_check(env: Dict[str, str]) -> Optional[str]:
    probe = [
        sys.executable,
        "-c",
        (
            "import importlib.util, sys; "
            "spec = importlib.util.find_spec('deepspeed'); "
            "sys.exit(0) if spec is None else None; "
            "import deepspeed; print('deepspeed_import_ok')"
        ),
    ]
    res = subprocess.run(
        probe,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    if res.returncode == 0:
        return None
    return (res.stdout or "") + (res.stderr or "")


def _inject_deepspeed_stub(env: Dict[str, str], output_dir: Path) -> Path:
    stub_root = output_dir / "_compat_stub"
    pkg_dir = stub_root / "deepspeed"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    init_file = pkg_dir / "__init__.py"
    init_file.write_text(
        "class DeepSpeedEngine:\n"
        "    pass\n"
        "__version__ = '0.0.0-stub'\n",
        encoding="utf-8",
    )
    py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(stub_root) + (os.pathsep + py_path if py_path else "")
    print(f"[ENV] Injected deepspeed stub at: {pkg_dir}")
    return pkg_dir


def build_swift_cmd(args: argparse.Namespace, swift_cmd: List[str], train_type_flag: str) -> List[str]:
    cmd = swift_cmd + [
        "rlhf",
        "--rlhf_type", "dpo",
        "--model", args.model,
        train_type_flag, args.train_type,
        "--dataset", args.dataset_path,
        "--output_dir", args.output_dir,
        "--torch_dtype", args.torch_dtype,
        "--num_train_epochs", str(args.num_train_epochs),
        "--learning_rate", str(args.learning_rate),
        "--per_device_train_batch_size", str(args.per_device_train_batch_size),
        "--per_device_eval_batch_size", str(args.per_device_eval_batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--max_length", str(args.max_length),
        "--split_dataset_ratio", str(args.split_dataset_ratio),
        "--data_seed", str(args.data_seed),
        "--seed", str(args.seed),
        "--dataset_num_proc", str(args.dataset_num_proc),
        "--dataloader_num_workers", str(args.dataloader_num_workers),
        "--warmup_ratio", str(args.warmup_ratio),
        "--logging_steps", str(args.logging_steps),
        "--save_steps", str(args.save_steps),
        "--eval_steps", str(args.eval_steps),
        "--save_total_limit", str(args.save_total_limit),
    ]

    if args.pass_optional_rlhf_args:
        if args.max_prompt_length is not None:
            cmd += ["--max_prompt_length", str(args.max_prompt_length)]
        if args.truncation_strategy:
            cmd += ["--truncation_strategy", args.truncation_strategy]
        cmd += ["--gradient_checkpointing", str(args.gradient_checkpointing).lower()]
        if args.beta is not None:
            cmd += ["--beta", str(args.beta)]
        if args.loss_type is not None:
            cmd += ["--loss_type", args.loss_type]

    if args.train_type == "lora":
        cmd += [
            "--lora_rank", str(args.lora_rank),
            "--lora_alpha", str(args.lora_alpha),
            "--lora_dropout", str(args.lora_dropout),
            "--target_modules", *args.target_modules,
        ]

    if args.deepspeed:
        cmd += ["--deepspeed", args.deepspeed]

    if args.extra:
        cmd += args.extra[1:] if args.extra[0] == "--" else args.extra

    return cmd


def _trainer_state_candidates(output_dir: Path) -> List[Path]:
    candidates = []
    direct = output_dir / "trainer_state.json"
    if direct.exists():
        candidates.append(direct)
    candidates.extend(output_dir.glob("checkpoint-*/trainer_state.json"))
    candidates.extend(output_dir.glob("*/trainer_state.json"))
    candidates.extend(output_dir.glob("*/checkpoint-*/trainer_state.json"))
    candidates.extend(output_dir.rglob("trainer_state.json"))
    unique: Dict[str, Path] = {}
    for p in candidates:
        try:
            unique[str(p.resolve())] = p
        except Exception:
            unique[str(p)] = p
    return sorted(unique.values(), key=lambda p: p.stat().st_mtime if p.exists() else 0)


def _load_log_history(output_dir: Path) -> List[Dict[str, object]]:
    candidates = _trainer_state_candidates(output_dir)
    if not candidates:
        return []
    state_file = candidates[-1]
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return []
    log_history = state.get("log_history", [])
    if not isinstance(log_history, list):
        return []
    return [rec for rec in log_history if isinstance(rec, dict)]


def _numeric_metric_keys(log_history: Iterable[Dict[str, object]]) -> List[str]:
    keys = set()
    for rec in log_history:
        for key, value in rec.items():
            if key in {"step", "epoch"}:
                continue
            if isinstance(value, (int, float)):
                keys.add(key)
    preferred = []
    for key in sorted(keys):
        low = key.lower()
        if any(token in low for token in ("loss", "reward", "accuracy", "margin", "logps", "logits")):
            preferred.append(key)
    return preferred or sorted(keys)


def _save_metrics_csv(log_history: List[Dict[str, object]], csv_path: Path) -> bool:
    if not log_history:
        return False
    metric_keys = _numeric_metric_keys(log_history)
    if not metric_keys:
        return False

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", *metric_keys])
        for rec in log_history:
            step = rec.get("step", "")
            epoch = rec.get("epoch", "")
            row = [step, epoch]
            for key in metric_keys:
                val = rec.get(key, "")
                row.append(f"{float(val):.8f}" if isinstance(val, (int, float)) else "")
            writer.writerow(row)
    return True


def _plot_metric_curves(log_history: List[Dict[str, object]], output_dir: Path) -> List[Path]:
    metric_keys = _numeric_metric_keys(log_history)
    if not log_history or not metric_keys:
        return []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("[WARN] matplotlib is not installed, skip plotting metric curves.")
        return []

    curve_dir = output_dir / "training_curves"
    curve_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for key in metric_keys:
        xs: List[int] = []
        ys: List[float] = []
        for idx, rec in enumerate(log_history):
            val = rec.get(key)
            if not isinstance(val, (int, float)):
                continue
            step = rec.get("step", idx)
            try:
                xs.append(int(step))
                ys.append(float(val))
            except Exception:
                continue
        if not xs:
            continue

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(xs, ys, linewidth=2, marker="o", markersize=3, label=key)
        ax.set_xlabel("Training Steps")
        ax.set_ylabel(key)
        ax.set_title(f"Swift DPO {key} Curve")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend()
        plt.tight_layout()
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("_") or "metric"
        save_path = curve_dir / f"{safe_name}_curve.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(save_path)

    return saved


def _save_latest_model_pointer(output_dir: Path) -> Optional[Path]:
    marker_names = {
        "adapter_config.json",
        "config.json",
        "model.safetensors",
        "pytorch_model.bin",
        "trainer_state.json",
    }
    candidates = [output_dir]
    candidates.extend(output_dir.glob("checkpoint-*"))
    candidates.extend(output_dir.glob("*/checkpoint-*"))
    candidates.extend(p.parent for p in output_dir.rglob("adapter_config.json"))
    candidates.extend(p.parent for p in output_dir.rglob("model.safetensors"))
    candidates.extend(p.parent for p in output_dir.rglob("pytorch_model.bin"))

    existing = []
    seen = set()
    for p in candidates:
        if not p.is_dir():
            continue
        try:
            key = str(p.resolve())
        except Exception:
            key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if any((p / name).exists() for name in marker_names):
            existing.append(p)
    if not existing:
        return None

    def sort_key(path: Path) -> Tuple[float, str]:
        return (path.stat().st_mtime, str(path))

    latest = sorted(existing, key=sort_key)[-1]
    pointer_path = output_dir / "latest_model_path.txt"
    pointer_path.write_text(str(latest.resolve()) + "\n", encoding="utf-8")
    return pointer_path


def _is_pycharm_debugging() -> bool:
    if any("pydevd" in name for name in sys.modules):
        return True
    if os.environ.get("PYCHARM_HOSTED"):
        return True
    joined_argv = " ".join(str(x) for x in sys.argv)
    return "pydevd.py" in joined_argv or ".pycharm_helpers" in joined_argv


def _run_shell_and_tee(cmd: List[str], env: Dict[str, str], log_path: Path) -> int:
    if os.name == "nt":
        raise RuntimeError("--swift-launch-method shell is only supported on POSIX systems.")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    shell_body = "set -o pipefail; " + shlex.join(cmd) + " 2>&1 | tee " + shlex.quote(str(log_path))
    shell_cmd = ["bash", "-lc", shell_body]
    proc = subprocess.Popen(shell_cmd, env=env)
    return proc.wait()


def _run_and_tee(
    cmd: List[str],
    env: Dict[str, str],
    log_path: Path,
    launch_method: str,
) -> int:
    if launch_method == "shell" or (
        launch_method == "auto" and os.name != "nt" and _is_pycharm_debugging()
    ):
        print("[INFO] Launch swift via shell wrapper to avoid PyCharm pydevd argument injection.")
        return _run_shell_and_tee(cmd, env, log_path)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="ignore") as log_f:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="ignore",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log_f.write(line)
        return proc.wait()


def _save_training_config(args: argparse.Namespace, cmd: List[str], output_dir: Path, stats: Dict[str, object]) -> Path:
    payload = vars(args).copy()
    payload["swift_command"] = cmd
    payload["dataset_stats"] = stats
    path = output_dir / "training_config.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _prepare_dataset(args: argparse.Namespace, output_dir: Path) -> Tuple[Path, Dict[str, object]]:
    dataset_path = Path(args.dataset_path).expanduser().resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    stats = _quick_validate_dpo_dataset(dataset_path)
    if stats["valid"] == 0:
        raise ValueError(f"No valid prompt/chosen/rejected rows found in dataset: {dataset_path}")

    if stats["invalid"] > 0:
        msg = (
            f"Dataset contains invalid rows: invalid={stats['invalid']} "
            f"(total={stats['total']}, valid={stats['valid']}). "
            f"First bad line={stats.get('first_bad_line')}, reason={stats.get('first_bad_reason')}."
        )
        if not args.auto_clean_invalid_jsonl:
            raise ValueError(msg + " Please use a clean JSONL file or add --auto-clean-invalid-jsonl.")

        cleaned_path = (
            Path(args.cleaned_dataset_path).expanduser().resolve()
            if args.cleaned_dataset_path
            else dataset_path.with_suffix(".clean.jsonl")
        )
        try:
            clean_stats = _write_clean_dpo_jsonl(dataset_path, cleaned_path)
        except PermissionError:
            cleaned_path = output_dir / f"{dataset_path.stem}.clean.jsonl"
            clean_stats = _write_clean_dpo_jsonl(dataset_path, cleaned_path)
        if clean_stats["kept"] <= 0:
            raise ValueError(f"{msg} Auto-clean produced 0 valid rows at: {cleaned_path}")
        print(
            f"[DATASET] Auto-cleaned dataset -> {cleaned_path} "
            f"(kept={clean_stats['kept']}, dropped={clean_stats['dropped']})"
        )
        dataset_path = cleaned_path
        stats = _quick_validate_dpo_dataset(dataset_path)

    original_dataset_path = dataset_path
    swift_dataset_path = output_dir / "training_data" / f"{dataset_path.stem}.swift_chat.jsonl"
    swift_stats = _write_swift_chat_dpo_jsonl(dataset_path, swift_dataset_path)
    if swift_stats["kept"] <= 0:
        raise ValueError(
            f"Swift chat-DPO conversion produced 0 valid rows from {dataset_path}. "
            f"stats={swift_stats}"
        )
    print(
        f"[DATASET] Converted to swift chat-DPO JSONL: {swift_dataset_path} "
        f"(kept={swift_stats['kept']}, dropped={swift_stats['dropped']})"
    )

    dataset_path = swift_dataset_path
    stats = {
        "total": swift_stats["total"],
        "valid": swift_stats["kept"],
        "invalid": swift_stats["dropped"],
        "source_dataset": str(original_dataset_path),
        "format": "messages/rejected_messages/tools",
    }

    if args.save_training_data_copy:
        saved_dataset, stats_path = _save_dataset_snapshot(dataset_path, output_dir, stats)
        print(f"[DATASET] Saved training dataset copy: {saved_dataset}")
        print(f"[DATASET] Saved dataset stats: {stats_path}")

    args.dataset_path = str(dataset_path)
    return dataset_path, stats


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_path, stats = _prepare_dataset(args, output_dir)

    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
        print(f"[ENV] CUDA_VISIBLE_DEVICES={args.cuda_visible_devices}")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", os.environ["PYTORCH_ALLOC_CONF"])

    try:
        swift_cmd = _swift_entry(args.swift_bin)
    except FileNotFoundError:
        if args.dry_run:
            print("[WARN] swift CLI not found, using placeholder command for dry-run.")
            swift_cmd = ["swift"]
        else:
            raise

    train_type_flag = _resolve_train_type_flag(args.swift_train_arg)
    cmd = build_swift_cmd(args, swift_cmd, train_type_flag)
    config_path = _save_training_config(args, cmd, output_dir, stats)

    print(f"[INFO] Use train-type arg: {train_type_flag}")
    print(f"[DATASET] path={dataset_path}")
    print(f"[DATASET] total={stats['total']} valid={stats['valid']} invalid={stats['invalid']}")
    print(f"[INFO] Saved training config: {config_path}")
    print("[RUN] " + _format_cmd(cmd))

    if args.dry_run:
        print("[INFO] Dry run enabled. Command not executed.")
        return

    run_env = _build_run_env(swift_cmd)
    _ensure_cuda_home(run_env, args.auto_set_cuda_home)

    if not args.deepspeed:
        ds_err = _deepspeed_import_check(run_env)
        if ds_err:
            if args.allow_deepspeed_stub:
                _inject_deepspeed_stub(run_env, output_dir)
                ds_err_retry = _deepspeed_import_check(run_env)
                if ds_err_retry:
                    raise RuntimeError("Detected broken deepspeed import and stub fallback failed.")
                print("[WARN] Using deepspeed stub fallback; real deepspeed features are disabled.")
            else:
                raise RuntimeError("Detected broken deepspeed import before training.")

    log_path = output_dir / "training.log"
    returncode = _run_and_tee(cmd, run_env, log_path, args.swift_launch_method)
    if returncode != 0:
        if args.retry_alt_train_arg and args.swift_train_arg == "auto":
            alt_flag = "--train_type" if train_type_flag == "--tuner_type" else "--tuner_type"
            retry_cmd = build_swift_cmd(args, swift_cmd, alt_flag)
            print(f"[WARN] Retry with alternate train-type arg: {alt_flag}")
            print("[RUN-RETRY] " + _format_cmd(retry_cmd))
            returncode = _run_and_tee(
                retry_cmd,
                run_env,
                output_dir / "training.retry.log",
                args.swift_launch_method,
            )
            if returncode != 0:
                raise RuntimeError(f"swift rlhf dpo failed on both train arg names. returncode={returncode}")
        else:
            raise RuntimeError(f"swift rlhf dpo failed. Check {log_path}. returncode={returncode}")

    model_pointer = _save_latest_model_pointer(output_dir)
    if model_pointer is not None:
        print(f"[INFO] Saved latest model pointer: {model_pointer}")

    log_history = _load_log_history(output_dir)
    if not log_history:
        print("[INFO] No log_history found in trainer_state.json, skip curve export.")
        return

    metrics_csv = output_dir / "training_metrics_history.csv"
    if _save_metrics_csv(log_history, metrics_csv):
        print(f"[INFO] Saved training metrics CSV: {metrics_csv}")

    curves = _plot_metric_curves(log_history, output_dir)
    for curve_path in curves:
        print(f"[INFO] Saved training curve: {curve_path}")


if __name__ == "__main__":
    main()
