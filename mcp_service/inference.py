"""
Inference module for the fine-tuned Qwen tool routing model.
Loads LoRA adapters and provides tool routing predictions.
Auto-detects base model from adapter config (supports 0.5B, 7B, etc.).
"""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ADAPTER_DIR = Path(__file__).parent.parent / "fine_tuning" / "model" / "lora_adapter"
METADATA_PATH = Path(__file__).parent.parent / "fine_tuning" / "data" / "metadata.json"
MAX_NEW_TOKENS = 128
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def detect_base_model():
    """Auto-detect base model name from adapter config."""
    adapter_config = ADAPTER_DIR / "adapter_config.json"
    if adapter_config.exists():
        with open(adapter_config) as f:
            cfg = json.load(f)
        base_model = cfg.get("base_model_name_or_path", "")
        if base_model:
            return base_model
    return DEFAULT_MODEL


class ToolRouter:
    """Tool routing using the fine-tuned Qwen + LoRA model."""

    def __init__(self):
        with open(METADATA_PATH) as f:
            self.metadata = json.load(f)

        self.system_prompt = self.metadata["system_prompt"]
        self.valid_tools = set(self.metadata["tools"])

        model_name = detect_base_model()
        print(f"  ToolRouter: base model = {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(ADAPTER_DIR), trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Detect device and dtype
        if torch.cuda.is_available():
            self.device = "cuda"
            model_dtype = torch.bfloat16 if "7B" in model_name else torch.float32
        else:
            self.device = "cpu"
            model_dtype = torch.float32

        print(f"  ToolRouter: device = {self.device}, dtype = {model_dtype}")

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=model_dtype,
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
        self.model.eval()
        self.model = self.model.to(self.device)

    def route(self, query: str) -> dict:
        """Given a user query, return routing decision."""
        prompt = (
            f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{query}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        raw_text = self.tokenizer.decode(generated, skip_special_tokens=False)

        # Parse response
        text = raw_text.strip()
        if "<|im_end|>" in text:
            text = text[:text.index("<|im_end|>")]

        try:
            result = json.loads(text.strip())
            # Validate tools
            result["tools"] = [t for t in result.get("tools", []) if t in self.valid_tools]
            if not result["tools"]:
                result["tools"] = list(self.valid_tools)  # fallback: call all
            return result
        except (json.JSONDecodeError, KeyError):
            # Fallback: call all tools
            return {
                "intent": "full_research",
                "tools": list(self.valid_tools),
                "ticker": "UNKNOWN",
                "time_range": "6mo",
                "parse_error": True,
                "raw": text[:200],
            }
