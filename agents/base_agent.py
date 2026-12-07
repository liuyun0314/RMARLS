"""
智能体基类，提供通用功能
"""
import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from pathlib import Path
import sys
from openai import OpenAI
sys.path.append(str(Path(__file__).parent.parent))

# 首先导入 config 以应用 GPU 配置
from config import MODEL_CONFIG, AGENT_CONFIG, GPU_CONFIG,API_CONFIG

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    # vLLM 作为推理后端
    from vllm import LLM, SamplingParams

    _VLLM_AVAILABLE = True    # 控制是否使用VLLM
    # _VLLM_AVAILABLE = False    # 控制是否使用VLLM
except ImportError:
    LLM = None  # type: ignore
    SamplingParams = None  # type: ignore
    _VLLM_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """智能体基类"""

    def __init__(self, agent_name: str, model_path: Optional[str] = None):
        self.agent_name = agent_name
        self.model_path = model_path or MODEL_CONFIG["model_path"]
        self.config = AGENT_CONFIG.get(agent_name, {})

        self.tokenizer: Optional[AutoTokenizer] = None
        # 保留一个 Transformers 模型句柄以兼容旧代码（如需要）
        self.model: Optional[AutoModelForCausalLM] = None
        # vLLM 推理后端
        self.vllm_model: Optional["LLM"] = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Initializing {agent_name} agent on device: {self.device}")

        self.cfg = API_CONFIG
        self._api_client = None
        if self.cfg.get("generation_backend") == "api":
            self._api_client = OpenAI(api_key=self.cfg.get("api_key"), base_url=self.cfg.get("base_url"))

    # -------------------------------------------------------------------------
    # 模型加载
    # -------------------------------------------------------------------------
    def load_model(self):
        """
        兼容旧接口的模型加载方法。

        - 如果安装了 vLLM，则优先加载 vLLM 模型（用于推理）。
        - 同时保留原来的 Transformers 加载逻辑，以便测试脚本等直接调用。
        """
        # ✅ API 模式：完全跳过本地加载
        if self.cfg.get("generation_backend") == "api":
            logger.info("API mode detected in load_model(): skip local model loading.")
            return


        # vLLM 已经加载过则直接返回
        if self.vllm_model is not None:
            return

        if _VLLM_AVAILABLE:
            self.load_vllm_model()
            return

        # 如果没有 vLLM，则退回到原来的 Transformers 加载方式
        logger.info(
            "vLLM is not available, falling back to Transformers AutoModelForCausalLM."
        )
        if self.model is not None:
            return

        logger.info(f"Loading HF model for {self.agent_name}: {self.model_path}")
        logger.info(f"GPU Config: CUDA_VISIBLE_DEVICES={GPU_CONFIG['visible_devices']}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            padding_side="right",
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model.eval()
        logger.info(f"HF model loaded successfully for {self.agent_name}")

    def load_vllm_model(self):
        """使用 vLLM 加载模型（仅用于推理）"""
        # ✅ API 模式：不使用 vLLM
        if self.cfg.get("generation_backend") == "api":
            logger.info("API mode detected in load_vllm_model(): skip vLLM backend.")
            return

        if self.vllm_model is not None:
            return

        if not _VLLM_AVAILABLE:
            raise ImportError(
                "vLLM is not installed. Please install `vllm` to use "
                "BaseAgent with the vLLM backend."
            )

        logger.info(f"Loading vLLM model for {self.agent_name}: {self.model_path}")
        logger.info(f"GPU Config: CUDA_VISIBLE_DEVICES={GPU_CONFIG['visible_devices']}")

        adapter_config_path = Path(self.model_path) / "adapter_config.json"
        is_lora_model = adapter_config_path.exists()

        if is_lora_model:
            logger.info("Detected LoRA adapter for vLLM backend...")

            # 读取 adapter_config 获取基础模型路径
            with open(adapter_config_path, "r", encoding="utf-8") as f:
                adapter_config = json.load(f)
            base_model_path = adapter_config.get(
                "base_model_name_or_path",
                MODEL_CONFIG["model_path"],
            )
            logger.info(f"Base model path (for vLLM): {base_model_path}")

            # 加载 tokenizer（从 adapter 路径或基础模型路径）
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path,
                    trust_remote_code=True,
                    padding_side="right",
                )
            except Exception:
                logger.info("Loading tokenizer from base model path for LoRA model")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    base_model_path,
                    trust_remote_code=True,
                    padding_side="right",
                )

            # 当前实现没有将 LoRA 适配器加载进 vLLM，只使用基础模型推理
            logger.warning(
                "LoRA adapter detected but current vLLM integration does not "
                "load LoRA weights. Inference will use the base model only."
            )

            self.vllm_model = LLM(
                model=base_model_path,
                tokenizer=base_model_path,
                trust_remote_code=True,
                gpu_memory_utilization=0.9,
            )
        else:
            logger.info("Loading standard model with vLLM backend (no LoRA adapter detected)")

            # 加载 tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                padding_side="right",
            )

            # 加载 vLLM 模型
            self.vllm_model = LLM(
                model=self.model_path,
                tokenizer=self.model_path,
                trust_remote_code=True,
            )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        logger.info(f"vLLM model loaded successfully for {self.agent_name}")

    # -------------------------------------------------------------------------
    # 生成响应（使用 vLLM）
    # -------------------------------------------------------------------------
    def generate_response(
        self,
        prompt: str,
        max_retries: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """
        生成 LLM 响应 - 使用与训练时完全一致的格式（不使用 chat template）
        推理后端优先使用 vLLM。
        """
        if self.vllm_model is None:
            self.load_vllm_model()

        max_retries = max_retries or self.config.get("max_retries", 3)
        timeout = self.config.get("timeout", 300)

        for attempt in range(max_retries):
            try:
                logger.info(
                    f"{self.agent_name} generating response "
                    f"(attempt {attempt + 1}/{max_retries})"
                )

                # ⚠️ 不使用 chat template，直接使用训练时的格式
                # 训练时格式：system_prefix + instruction + 输入 + 格式要求 + 【输出】
                formatted_prompt = prompt
                logger.info("Using training-time format (no chat template)")
                logger.info(f"Prompt length: {len(formatted_prompt)} chars")
                logger.info(
                    f"Prompt ending (last 200 chars): ...{formatted_prompt[-200:]}"
                )

                # vLLM 生成参数：贪婪解码，尽量贴近原先 do_sample=False 的逻辑
                max_new_tokens = 25000
                use_temperature = 0.0 if temperature is None else float(temperature)
                sampling_params = SamplingParams(
                    max_tokens=max_new_tokens,
                    temperature=use_temperature,
                    top_p=1.0,
                )

                start_time = time.time()
                outputs = self.vllm_model.generate(
                    [formatted_prompt],
                    sampling_params=sampling_params,
                )
                generation_time = time.time() - start_time

                if not outputs:
                    raise RuntimeError("vLLM returned empty outputs")

                first_output = outputs[0]

                # token cost
                input_token_ids = first_output.prompt_token_ids  # List[int]
                input_tokens = len(input_token_ids)
                output_token_ids = first_output.outputs[0].token_ids  # List[int]
                output_tokens = len(output_token_ids)
                total_tokens = input_tokens + output_tokens
                print(f"Token cost: {total_tokens} tokens")

                if not first_output.outputs:
                    raise RuntimeError("vLLM returned no candidate outputs")

                response = first_output.outputs[0].text
                response = response.strip()

                if len(response) < 10:
                    logger.warning(f"Response too short: {len(response)} characters")
                    continue

                logger.info(
                    f"{self.agent_name} response generated successfully "
                    f"in {generation_time:.2f}s"
                )
                return response

            except Exception as e:
                logger.error(
                    f"{self.agent_name} generation error "
                    f"(attempt {attempt + 1}): {e}"
                )
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)  # 指数退避

        raise Exception(
            f"{self.agent_name} failed to generate response after {max_retries} attempts"
        )

    # -------------------------------------------------------------------------
    # 生成响应（使用 API）
    # -------------------------------------------------------------------------
    def generate_response_api(self, prompt: str, max_retries: Optional[int] = None) -> str:
        """
        生成 LLM 响应 - 使用与训练时完全一致的格式（不使用 chat template）
        推理后端优先使用 vLLM。
        """
        if self._api_client is None:
            raise RuntimeError("API client not initialized; set generation_backend='api'")

        chunk_size = 1
        messages = [
            {"role": "user", "content": prompt}
        ]
        resp = self._api_client.chat.completions.create(
            model=self.cfg.get("model"),
            messages=messages,
            extra_body={"enable_thinking": True},
            stream=False,
            temperature=self.cfg.get("temperature"),
            n=chunk_size,
            max_tokens=8192,
        )
        # 适配到内部统一格式
        response = resp.choices[0].message.content
        return response

    # -------------------------------------------------------------------------
    # JSON 解析相关工具
    # -------------------------------------------------------------------------
    def extract_first_json(self, s: str) -> dict:
        """从文本中提取第一个完整的 JSON 对象"""
        s = s.lstrip("\ufeff").strip()
        start = s.find("{")
        if start == -1:
            raise ValueError("No JSON object found")

        depth = 0
        in_str = False
        esc = False
        end = -1

        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break

        if end == -1:
            raise ValueError("Unbalanced braces")

        return json.loads(s[start : end + 1])

    def parse_json_response(self, response: str) -> Dict[str, Any]:
        """解析 JSON 响应（容错处理各种包裹形式）"""
        json_str = None
        try:
            cleaned_response = response.strip()

            # 1) ```json 代码块
            if "```json" in cleaned_response:
                start_idx = cleaned_response.find("```json") + 7
                end_idx = cleaned_response.find("```", start_idx)
                if end_idx != -1:
                    json_str = cleaned_response[start_idx:end_idx].strip()
                else:
                    json_str = cleaned_response[start_idx:].strip()

            # 2) 普通 ``` 代码块
            elif "```" in cleaned_response:
                start_idx = cleaned_response.find("```") + 3
                end_idx = cleaned_response.find("```", start_idx)
                if end_idx != -1:
                    potential_json = cleaned_response[start_idx:end_idx].strip()
                    if potential_json.startswith("{") or potential_json.startswith("["):
                        json_str = potential_json

            # 3) 整体就是 JSON
            if json_str is None:
                if cleaned_response.startswith("{") or cleaned_response.startswith("["):
                    json_str = cleaned_response
                else:
                    # 4) 在文本中查找第一个 JSON 结构
                    start_chars = ["{", "["]
                    end_chars = {"[": "]", "{": "}"}

                    start_idx = -1
                    start_char = ""
                    for ch in start_chars:
                        idx = cleaned_response.find(ch)
                        if idx != -1 and (start_idx == -1 or idx < start_idx):
                            start_idx = idx
                            start_char = ch

                    if start_idx == -1:
                        raise ValueError("No JSON structure found in response")

                    end_char = end_chars[start_char]
                    end_idx = self._find_matching_bracket(
                        cleaned_response, start_idx, start_char, end_char
                    )
                    if end_idx == -1:
                        raise ValueError("Invalid JSON structure in response")

                    json_str = cleaned_response[start_idx : end_idx + 1]

            json_str = self._clean_json_string(json_str)
            parsed_data = self._try_parse_json(json_str)

            logger.info(f"{self.agent_name} JSON response parsed successfully")
            return parsed_data

        except json.JSONDecodeError as e:
            logger.error(f"{self.agent_name} JSON parsing error: {e}")
            logger.error(
                "Problematic JSON string (first 500 chars): "
                f"{json_str[:500] if json_str is not None else 'N/A'}..."
            )
            logger.error(
                "Problematic JSON string (last 500 chars): "
                f"...{json_str[-500:] if json_str is not None and len(json_str) > 500 else 'N/A'}"
            )
            logger.error(
                f"Raw response (first 1000 chars): {response[:1000]}..."
            )
            logger.error(
                "Raw response (last 500 chars): "
                f"...{response[-500:] if len(response) > 500 else response}"
            )

            # 保存问题响应到文件便于调试
            try:
                debug_file = (
                    Path(__file__).parent.parent
                    / "data"
                    / f"{self.agent_name}_failed_response.txt"
                )
                debug_file.parent.mkdir(parents=True, exist_ok=True)
                with open(debug_file, "w", encoding="utf-8") as f:
                    f.write("=== Failed Response ===\n")
                    f.write(f"Agent: {self.agent_name}\n")
                    f.write(f"Error: {e}\n")
                    f.write("\n=== Raw Response ===\n")
                    f.write(response)
                    f.write("\n\n=== Extracted JSON String ===\n")
                    f.write(json_str if json_str is not None else "N/A")
                logger.info(f"Failed response saved to: {debug_file}")
            except Exception as save_error:
                logger.warning(f"Could not save debug file: {save_error}")

            raise ValueError(f"Invalid JSON response from {self.agent_name}: {e}")

        except Exception as e:
            logger.error(f"{self.agent_name} response parsing error: {e}")
            raise

    def _find_matching_bracket(
        self, text: str, start_idx: int, start_char: str, end_char: str
    ) -> int:
        """找到匹配的结束括号位置"""
        count = 0
        for i in range(start_idx, len(text)):
            if text[i] == start_char:
                count += 1
            elif text[i] == end_char:
                count -= 1
                if count == 0:
                    return i
        return -1

    def _clean_json_string(self, json_str: str) -> str:
        """清理 JSON 字符串"""
        lines = json_str.split("\n")
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped:
                cleaned_lines.append(stripped)

        cleaned_json = " ".join(cleaned_lines)
        cleaned_json = cleaned_json.replace(",,", ",")
        cleaned_json = cleaned_json.replace(",}", "}")
        cleaned_json = cleaned_json.replace(",]", "]")
        return cleaned_json

    def _try_parse_json(self, json_str: str) -> Dict[str, Any]:
        """尝试多种方法解析 JSON"""
        # 方法 1：直接解析
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.debug(f"Direct parsing failed: {e}")

        # 方法 2：修复引号问题
        try:
            fixed_json = json_str.replace("'", '"')
            return json.loads(fixed_json)
        except json.JSONDecodeError as e:
            logger.debug(f"Quote-fixed parsing failed: {e}")

        # 方法 3：如果是数组，逐个元素解析
        try:
            if json_str.strip().startswith("[") and json_str.strip().endswith("]"):
                return self._parse_json_array(json_str)
        except Exception as e:
            logger.debug(f"Array parsing failed: {e}")

        raise json.JSONDecodeError(
            f"Failed to parse JSON: {json_str[:100]}...", json_str, 0
        )

    def _parse_json_array(self, json_str: str) -> List[Dict[str, Any]]:
        """解析 JSON 数组（简单切分，每个元素是一个对象）"""
        content = json_str.strip()[1:-1].strip()

        objects: List[Dict[str, Any]] = []
        depth = 0
        current_obj = ""

        for ch in content:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1

            current_obj += ch

            if depth == 0 and ch == "}":
                try:
                    obj = json.loads(current_obj.strip().rstrip(","))
                    objects.append(obj)
                except Exception:
                    pass
                current_obj = ""

        return objects

    # -------------------------------------------------------------------------
    # 抽象接口 & 执行封装
    # -------------------------------------------------------------------------
    @abstractmethod
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理输入数据并返回结果"""
        raise NotImplementedError

    def validate_output(self, output_data: Dict[str, Any]) -> bool:
        """验证输出数据的格式和内容；子类可重写"""
        return True

    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """执行智能体任务的主入口"""
        try:
            logger.info(f"Executing {self.agent_name} with input data")

            result = self.process(input_data)

            if not self.validate_output(result):
                raise ValueError(f"Output validation failed for {self.agent_name}")

            logger.info(f"{self.agent_name} execution completed successfully")
            return result

        except Exception as e:
            logger.error(f"{self.agent_name} execution failed: {e}")
            raise

    def __del__(self):
        """清理资源"""
        try:
            if hasattr(self, "model") and self.model is not None:
                del self.model
            if hasattr(self, "vllm_model") and self.vllm_model is not None:
                del self.vllm_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            # 析构中不再抛出异常
            pass
