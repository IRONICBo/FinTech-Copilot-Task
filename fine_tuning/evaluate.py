"""
Before/After Evaluation: Zero-shot Qwen vs Fine-tuned LoRA model.

Usage:
  python evaluate.py                # auto-detect model from saved adapter
  python evaluate.py --model 0.5b   # explicit model size
  python evaluate.py --model 7b     # evaluate 7B model

Evaluates on:
1. Valid JSON output rate
2. Tool selection accuracy (exact match of tool list)
3. Ticker extraction accuracy
4. Intent classification accuracy
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
MAX_NEW_TOKENS = 128

MODEL_PRESETS = {
    "0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
}


def detect_base_model():
    """Auto-detect base model from saved adapter config."""
    adapter_config = MODEL_DIR / "lora_adapter" / "adapter_config.json"
    if adapter_config.exists():
        with open(adapter_config) as f:
            cfg = json.load(f)
        base_model = cfg.get("base_model_name_or_path", "")
        if base_model:
            return base_model
    return MODEL_PRESETS["0.5b"]


def load_test_data():
    with open(DATA_DIR / "test.json") as f:
        return json.load(f)


def build_prompt(sample: dict) -> str:
    """Build the ChatML prompt (without assistant response)."""
    return (
        f"<|im_start|>system\n{sample['system']}<|im_end|>\n"
        f"<|im_start|>user\n{sample['query']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def parse_response(text: str) -> dict:
    """Try to parse the model response as JSON."""
    # Clean up: take only the first line or up to <|im_end|>
    text = text.strip()
    if "<|im_end|>" in text:
        text = text[:text.index("<|im_end|>")]
    text = text.strip()

    # Try to find JSON in the response
    try:
        # Direct parse
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to extract JSON from within the text
    for start_char in ["{", "["]:
        idx = text.find(start_char)
        if idx >= 0:
            try:
                return json.loads(text[idx:])
            except json.JSONDecodeError:
                pass

    return None


def generate_response(model, tokenizer, prompt: str, device: str) -> str:
    """Generate a response from the model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode only the generated part
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=False)


def evaluate_model(model, tokenizer, test_data, device, label="Model"):
    """Evaluate a model on test data and return metrics."""
    print(f"\nEvaluating {label}...")
    results = {
        "valid_json": 0,
        "correct_tools": 0,
        "correct_ticker": 0,
        "correct_intent": 0,
        "total": len(test_data),
        "examples": [],
    }

    for i, sample in enumerate(test_data):
        expected = json.loads(sample["response"])
        prompt = build_prompt(sample)
        raw_response = generate_response(model, tokenizer, prompt, device)
        parsed = parse_response(raw_response)

        is_valid = parsed is not None
        tools_match = False
        ticker_match = False
        intent_match = False

        if is_valid:
            results["valid_json"] += 1
            pred_tools = sorted(parsed.get("tools", []))
            exp_tools = sorted(expected["tools"])
            tools_match = pred_tools == exp_tools

            pred_ticker = parsed.get("ticker", "").upper()
            exp_ticker = expected["ticker"].upper()
            ticker_match = pred_ticker == exp_ticker

            pred_intent = parsed.get("intent", "")
            exp_intent = expected["intent"]
            intent_match = pred_intent == exp_intent

        if tools_match:
            results["correct_tools"] += 1
        if ticker_match:
            results["correct_ticker"] += 1
        if intent_match:
            results["correct_intent"] += 1

        # Save every example for full comparison
        results["examples"].append({
            "index": i,
            "query": sample["query"],
            "expected": expected,
            "predicted": parsed,
            "raw": raw_response[:300],
            "valid_json": is_valid,
            "tools_match": tools_match,
            "ticker_match": ticker_match,
            "intent_match": intent_match,
        })

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(test_data)}] "
                  f"JSON: {results['valid_json']}/{i+1} "
                  f"Tools: {results['correct_tools']}/{i+1} "
                  f"Ticker: {results['correct_ticker']}/{i+1}")

    n = results["total"]
    results["metrics"] = {
        "valid_json_rate": results["valid_json"] / n,
        "tool_accuracy": results["correct_tools"] / n,
        "ticker_accuracy": results["correct_ticker"] / n,
        "intent_accuracy": results["correct_intent"] / n,
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model")
    parser.add_argument(
        "--model", type=str, default=None,
        choices=list(MODEL_PRESETS.keys()),
        help="Model size (default: auto-detect from adapter config)",
    )
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--wandb-project", type=str, default="fintech-copilot", help="Wandb project name")
    args = parser.parse_args()
    use_wandb = not args.no_wandb

    # Determine model name and size
    if args.model:
        model_name = MODEL_PRESETS[args.model]
        model_size = args.model
    else:
        model_name = detect_base_model()
        model_size = "7b" if "7B" in model_name else "0.5b"

    print("=" * 70)
    print("Before/After Evaluation: Tool Routing & Intent Classification")
    print(f"Model: {model_name}")
    print("=" * 70)

    test_data = load_test_data()
    print(f"Test samples: {len(test_data)}")

    # Detect device
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "cpu"  # MPS has memory issues with generation
    else:
        device = "cpu"
    print(f"Device: {device}")

    # --- BEFORE: Zero-shot base model ---
    print("\n" + "=" * 70)
    print(f"BEFORE: Zero-shot {model_name} (no fine-tuning)")
    print("=" * 70)

    # Use bfloat16 on CUDA for 7B, float32 otherwise
    model_dtype = torch.bfloat16 if (device == "cuda" and model_size == "7b") else torch.float32
    print(f"Dtype: {model_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=model_dtype,
        trust_remote_code=True,
    ).to(device)
    base_model.eval()

    base_results = evaluate_model(base_model, tokenizer, test_data, device, "Zero-shot")

    # Free memory
    del base_model
    if device == "cuda":
        torch.cuda.empty_cache()

    # --- AFTER: Fine-tuned LoRA model ---
    print("\n" + "=" * 70)
    print(f"AFTER: Fine-tuned {model_name} + LoRA")
    print("=" * 70)

    adapter_dir = MODEL_DIR / "lora_adapter"
    ft_base = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=model_dtype,
        trust_remote_code=True,
    )
    ft_model = PeftModel.from_pretrained(ft_base, str(adapter_dir)).to(device)
    ft_model.eval()

    ft_tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir), trust_remote_code=True)
    if ft_tokenizer.pad_token is None:
        ft_tokenizer.pad_token = ft_tokenizer.eos_token

    ft_results = evaluate_model(ft_model, ft_tokenizer, test_data, device, "Fine-tuned")

    # --- COMPARISON ---
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)

    bm = base_results["metrics"]
    fm = ft_results["metrics"]

    print(f"\n{'Metric':<25} {'Zero-shot':>12} {'Fine-tuned':>12} {'Improvement':>12}")
    print("-" * 62)
    for key, label in [
        ("valid_json_rate", "Valid JSON"),
        ("tool_accuracy", "Tool Selection"),
        ("ticker_accuracy", "Ticker Extraction"),
        ("intent_accuracy", "Intent Classification"),
    ]:
        b = bm[key]
        f_ = fm[key]
        print(f"{label:<25} {b:>11.1%} {f_:>11.1%} {f_-b:>+11.1%}")

    # Show corrected examples
    print("\n" + "-" * 70)
    print("Examples where fine-tuned model corrects zero-shot:")
    print("-" * 70)

    count = 0
    for be, fe in zip(base_results["examples"], ft_results["examples"]):
        if not be["tools_match"] and fe["tools_match"]:
            print(f"\n  Query: '{be['query']}'")
            print(f"  Expected:   {be['expected']}")
            print(f"  Zero-shot:  {be['predicted']}")
            print(f"  Fine-tuned: {fe['predicted']} [CORRECT]")
            count += 1
            if count >= 5:
                break

    # Save results
    comparison = {
        "model": model_name,
        "model_size": model_size,
        "device": device,
        "test_samples": len(test_data),
        "zero_shot": bm,
        "fine_tuned": fm,
        "improvement": {k: fm[k] - bm[k] for k in bm},
    }
    with open(MODEL_DIR / "comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)

    # Save ALL examples for full comparison (0.5b vs 7b analysis)
    with open(MODEL_DIR / "eval_details.json", "w") as f:
        json.dump({
            "model": model_name,
            "model_size": model_size,
            "zero_shot_examples": base_results["examples"],
            "fine_tuned_examples": ft_results["examples"],
        }, f, indent=2, default=str)

    # Upload to wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project=args.wandb_project,
                name=f"eval-{model_size}",
                settings=wandb.Settings(host=""),
                config={
                    "model": model_name,
                    "model_size": model_size,
                    "test_samples": len(test_data),
                    "device": device,
                },
            )

            # Log metrics
            wandb.log({
                "zero_shot/valid_json_rate": bm["valid_json_rate"],
                "zero_shot/tool_accuracy": bm["tool_accuracy"],
                "zero_shot/ticker_accuracy": bm["ticker_accuracy"],
                "zero_shot/intent_accuracy": bm["intent_accuracy"],
                "fine_tuned/valid_json_rate": fm["valid_json_rate"],
                "fine_tuned/tool_accuracy": fm["tool_accuracy"],
                "fine_tuned/ticker_accuracy": fm["ticker_accuracy"],
                "fine_tuned/intent_accuracy": fm["intent_accuracy"],
                "improvement/valid_json_rate": fm["valid_json_rate"] - bm["valid_json_rate"],
                "improvement/tool_accuracy": fm["tool_accuracy"] - bm["tool_accuracy"],
                "improvement/ticker_accuracy": fm["ticker_accuracy"] - bm["ticker_accuracy"],
                "improvement/intent_accuracy": fm["intent_accuracy"] - bm["intent_accuracy"],
            })

            # Upload comparison and details as artifacts
            artifact = wandb.Artifact(
                name=f"eval-results-{model_size}",
                type="evaluation",
                description=f"Evaluation results for {model_name} (zero-shot vs fine-tuned)",
                metadata=comparison,
            )
            artifact.add_file(str(MODEL_DIR / "comparison.json"))
            artifact.add_file(str(MODEL_DIR / "eval_details.json"))
            wandb.log_artifact(artifact)

            wandb.finish()
            print(f"\n  Eval results uploaded to wandb project '{args.wandb_project}'")
        except ImportError:
            print("\n  Wandb not installed, skipping upload")

    print(f"\nResults saved to: {MODEL_DIR / 'comparison.json'}")
    print(f"Full details saved to: {MODEL_DIR / 'eval_details.json'} ({len(base_results['examples'])} items each)")


if __name__ == "__main__":
    main()
