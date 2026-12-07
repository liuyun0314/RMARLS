"""
配置文件：定义系统全局配置参数
"""
import os
import torch
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent

# 数据目录
# DATA_DIR = PROJECT_ROOT / "data_jsons"
DATA_DIR = "/home/yunliu/Code/5/dfjsp-llm/data_jsons"
PROMPTS_DIR = "/home/yunliu/Code/5/dfjsp-llm/prompts"
# PROMPTS_DIR = PROJECT_ROOT / "prompts"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)
# 创建必要目录
# for dir_path in [DATA_DIR, PROMPTS_DIR, MODELS_DIR]:
#     dir_path.mkdir(exist_ok=True)


# ==================== GPU配置 ====================
# 在这里统一设置使用的GPU
GPU_CONFIG = {
    # 指定使用哪些GPU，例如：
    # "0" - 只使用0号GPU
    # "0,1" - 使用0号和1号GPU
    # "0,2,4" - 使用0、2、4号GPU
    # "" - 使用所有可用GPU
    "visible_devices": "1,2,3",  # 使用4张GPU进行训练
    # "visible_devices": "4",   # 使用4张GPU进行训练    # "0,1,2,3,4,5"

    # 是否在导入时立即应用
    "apply_on_import": False,  # 改为False,允许各脚本自行设置GPU
}

# 应用GPU配置（只有当环境变量未设置且apply_on_import为True时才应用）
if GPU_CONFIG["apply_on_import"] and GPU_CONFIG["visible_devices"]:
    # 只有当CUDA_VISIBLE_DEVICES未设置时才应用config中的设置
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_CONFIG["visible_devices"]
        print(f"[GPU CONFIG from config.py] Set CUDA_VISIBLE_DEVICES={GPU_CONFIG['visible_devices']}")
    else:
        print(f"[GPU CONFIG] CUDA_VISIBLE_DEVICES already set to {os.environ['CUDA_VISIBLE_DEVICES']}, not overriding")

# 计算实际可用的GPU数量
if GPU_CONFIG["visible_devices"]:
    num_gpus = len([d.strip() for d in GPU_CONFIG["visible_devices"].split(',') if d.strip()])
else:
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1

# 模型配置
MODEL_CONFIG = {
    "base_model_name": "Qwen/Qwen3-8B",
    "model_path": "/data/llm/yunliu/Qwen3-8B",  # 模型路径
    "max_length": 25000,  # 模型处理序列的最大长度（实际序列约4608 tokens）
    "temperature": 0.1,
    "top_p": 0.9,
    "do_sample": True,
}

# GRPO微调配置 - 根据GPU数量动态调整参数
if num_gpus >= 8:
    # 8卡配置
    batch_size = 4    # 每个GPU处理的样本数量
    grad_accum = 2    # 梯度累计步数，实际的训练效果相当于 batch_size * grad_accum
elif num_gpus >= 4:
    # 4卡配置
    batch_size = 1    # 4
    grad_accum = 8    # 4
elif num_gpus >= 2:
    # 2卡配置 - 优化显存使用
    batch_size = 1  # 降低到1以节省显存
    grad_accum = 16  # 增加梯度累积保持有效batch size=16
else:
    # 单卡配置
    batch_size = 1
    grad_accum = 16

GRPO_CONFIG = {
    "learning_rate": 1e-5,
    "batch_size": batch_size,
    "gradient_accumulation_steps": grad_accum,
    "num_epochs": 3,
    "warmup_steps": 100,
    "save_steps": 500,
    "logging_steps": 5,    # 记录训练指标的步数，越小则记录的越频繁
    "output_dir": str(MODELS_DIR / "grpo_finetuned"),
    "beta": 0.1,  # GRPO超参数
    "num_gpus": num_gpus,  # 记录GPU数量用于调试
}

# 遗传算法配置
GA_CONFIG = {
    "population_size": 30,
    "generations": 200,
    "crossover_prob": 0.8,
    "mutation_prob": 0.2,
    "tournament_size": 5,
    "elitism_ratio": 0.1,
}

# 调度系统配置
SCHEDULING_CONFIG = {
    "max_makespan": 10000,
    "time_precision": 1,  # 时间精度
    "conflict_tolerance": 0,  # 冲突容忍度
}

# 智能体配置
AGENT_CONFIG = {
    "scheduler_generator": {
        "max_retries": 3,
        "timeout": 300,
    },
    "disruption_analyzer": {
        "max_retries": 2,
        "timeout": 180,
    },
    "rescheduler": {
        "max_retries": 3,
        "timeout": 300,
    }
}

# 日志配置
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": str(PROJECT_ROOT / "logs" / "dfjsp.log"),
}

# 创建日志目录
(PROJECT_ROOT / "logs").mkdir(exist_ok=True)

# API访问配置
API_CONFIG = {
    "model": "qwen-max-latest",
    "api_key":"sk-c08912e780b543ca95c3c0676d2a3b2f",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "temperature":1.0,
    "check_temperature": 0.3,
    "generation_backend": "local"    # "local" or "api"
}