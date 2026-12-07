# RMARLS

RMARLS contains code and datasets for language-model-based dynamic flexible job shop scheduling. The scheduler takes the operations ready in the current time window and returns an ordered list of operations for each selected machine. Rule-generated schedules provide examples for supervised fine-tuning (SFT). For direct preference optimization (DPO), the preference-data generator samples alternative actions, completes each candidate schedule with a greedy policy, and compares feasibility and makespan.

# Requirements
Python 3.11 is recommended. The archive does not pin package versions. For local model training, use a CUDA-capable NVIDIA GPU, a compatible PyTorch build, and access to the Qwen2.5-7B-Instruct weights or a local checkpoint. The launchers default to LoRA and bfloat16. Select a supported precision with --torch-dtype if needed.

