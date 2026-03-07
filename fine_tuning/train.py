"""
Fine-tuning Qwen2.5 with LoRA for Tool Routing & Intent Classification.

Supports multiple model sizes:
  python train.py                    # default: Qwen2.5-0.5B-Instruct
  python train.py --model 0.5b      # explicit: 0.5B
  python train.py --model 7b        # Qwen2.5-7B-Instruct
  python train.py --no-wandb        # disable wandb logging

This script:
1. Loads the synthetic tool routing dataset
2. Formats data in ChatML format for Qwen
3. Applies LoRA adapters using peft
4. Trains with wandb logging (optional)
5. Saves the LoRA adapters and reports metrics
"""

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

# Model presets: (hf_name, batch_size, max_length, lora_r, dtype)
MODEL_PRESETS = {
    "0.5b": {
        "hf_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "batch_size": 4,
        "max_length": 256,
        "lora_r": 16,
        "lora_alpha": 32,
        "torch_dtype": torch.float32,
    },
    "7b": {
        "hf_name": "Qwen/Qwen2.5-7B-Instruct",
        "batch_size": 2,
        "max_length": 256,
        "lora_r": 16,
        "lora_alpha": 32,
        "torch_dtype": torch.bfloat16,
    },
}

# Defaults (can be overridden by preset)
NUM_EPOCHS = 2
LEARNING_RATE = 2e-4
LORA_DROPOUT = 0.05


def format_chatml(sample: dict) -> str:
    """Format a sample into ChatML format for Qwen."""
    return (
        f"<|im_start|>system\n{sample['system']}<|im_end|>\n"
        f"<|im_start|>user\n{sample['query']}<|im_end|>\n"
        f"<|im_start|>assistant\n{sample['response']}<|im_end|>"
    )


def load_and_tokenize(tokenizer, max_length=256):
    """Load data and tokenize into input_ids + labels."""
    with open(DATA_DIR / "train.json") as f:
        train_raw = json.load(f)
    with open(DATA_DIR / "test.json") as f:
        test_raw = json.load(f)

    def tokenize_samples(samples):
        result = []
        for s in samples:
            full_text = format_chatml(s)

            # Tokenize full conversation
            encodings = tokenizer(
                full_text,
                truncation=True,
                max_length=max_length,
                padding=False,
            )
            input_ids = encodings["input_ids"]
            attention_mask = encodings["attention_mask"]

            # Create labels: mask everything before "assistant\n"
            # Only compute loss on the assistant response
            full_tokens = tokenizer.encode(full_text, add_special_tokens=False)

            # Find where assistant response starts
            prompt_text = (
                f"<|im_start|>system\n{s['system']}<|im_end|>\n"
                f"<|im_start|>user\n{s['query']}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            prompt_len = len(prompt_ids)

            # Labels: -100 for prompt tokens, actual ids for response
            labels = [-100] * prompt_len + input_ids[prompt_len:]

            # Ensure same length
            labels = labels[:len(input_ids)]
            if len(labels) < len(input_ids):
                labels += [-100] * (len(input_ids) - len(labels))

            result.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            })
        return result

    train_data = tokenize_samples(train_raw)
    test_data = tokenize_samples(test_raw)

    train_dataset = Dataset.from_list(train_data)
    test_dataset = Dataset.from_list(test_data)

    return train_dataset, test_dataset, len(train_raw), len(test_raw)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen with LoRA for tool routing")
    parser.add_argument(
        "--model", type=str, default="0.5b",
        choices=list(MODEL_PRESETS.keys()),
        help="Model size preset (default: 0.5b)",
    )
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--wandb-project", type=str, default="fintech-copilot", help="Wandb project name")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    return parser.parse_args()


def main():
    args = parse_args()
    preset = MODEL_PRESETS[args.model]
    model_name = preset["hf_name"]
    batch_size = args.batch_size or preset["batch_size"]
    max_length = preset["max_length"]
    lora_r = preset["lora_r"]
    lora_alpha = preset["lora_alpha"]
    model_dtype = preset["torch_dtype"]
    num_epochs = args.epochs or NUM_EPOCHS
    learning_rate = args.lr or LEARNING_RATE
    use_wandb = not args.no_wandb

    print("=" * 60)
    print(f"Tool Routing Fine-Tuning: {model_name} + LoRA")
    print("=" * 60)

    # Detect device
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"\nDevice: {device}")

    # For MPS, force float32 (bfloat16 not well supported)
    if device == "mps" and model_dtype == torch.bfloat16:
        model_dtype = torch.float32
        print("  Note: Switched to float32 for MPS compatibility")

    # Wandb setup
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project=args.wandb_project,
                name=f"lora-{args.model}-r{lora_r}",
                settings=wandb.Settings(host=""),
                config={
                    "model": model_name,
                    "model_size": args.model,
                    "lora_r": lora_r,
                    "lora_alpha": lora_alpha,
                    "lora_dropout": LORA_DROPOUT,
                    "epochs": num_epochs,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "max_length": max_length,
                    "device": device,
                },
            )
            print(f"\n  Wandb: logging to project '{args.wandb_project}'")
        except ImportError:
            print("\n  Wandb: not installed, falling back to no logging")
            use_wandb = False

    # 1. Load tokenizer
    print(f"\n[1/5] Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load and tokenize data
    print("\n[2/5] Loading and tokenizing dataset...")
    train_dataset, test_dataset, n_train, n_test = load_and_tokenize(tokenizer, max_length)
    print(f"  Train: {n_train} samples")
    print(f"  Test:  {n_test} samples")

    # 3. Load model
    print(f"\n[3/5] Loading base model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=model_dtype,
        trust_remote_code=True,
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    # 4. Apply LoRA
    print(f"\n[4/5] Applying LoRA (r={lora_r}, alpha={lora_alpha})")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100 * trainable_params / total_params
    print(f"  Trainable: {trainable_params:,} / {total_params:,} ({pct:.2f}%)")

    # 5. Train
    print(f"\n[5/5] Training for {num_epochs} epochs...")

    output_dir = MODEL_DIR / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine precision flags
    use_bf16 = (device == "cuda" and model_dtype == torch.bfloat16)
    use_fp16 = False

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=10,
        report_to="wandb" if use_wandb else "none",
        run_name=f"lora-{args.model}-r{lora_r}" if use_wandb else None,
        seed=42,
        fp16=use_fp16,
        bf16=use_bf16,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        max_length=max_length,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
    )

    train_result = trainer.train()

    # Results
    print("\n" + "=" * 60)
    print("Training Results")
    print("=" * 60)
    print(f"  Training Loss: {train_result.training_loss:.4f}")
    print(f"  Runtime: {train_result.metrics['train_runtime']:.1f}s")

    eval_results = trainer.evaluate()
    print(f"  Eval Loss: {eval_results['eval_loss']:.4f}")

    # Save LoRA adapters
    adapter_dir = MODEL_DIR / "lora_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"\n  LoRA adapters saved to: {adapter_dir}")

    # Save metrics
    metrics = {
        "model": model_name,
        "model_size": args.model,
        "training_loss": train_result.training_loss,
        "eval_loss": eval_results["eval_loss"],
        "runtime_seconds": train_result.metrics["train_runtime"],
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": pct,
        "epochs": num_epochs,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "train_samples": n_train,
        "test_samples": n_test,
        "device": device,
    }
    with open(MODEL_DIR / "training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Log final metrics and upload adapter to wandb
    if use_wandb:
        import wandb
        wandb.log({
            "final/train_loss": train_result.training_loss,
            "final/eval_loss": eval_results["eval_loss"],
            "final/runtime_seconds": train_result.metrics["train_runtime"],
            "final/trainable_pct": pct,
        })

        # Upload LoRA adapter as wandb artifact
        artifact = wandb.Artifact(
            name=f"lora-adapter-{args.model}",
            type="model",
            description=f"LoRA adapter for {model_name} (r={lora_r}, alpha={lora_alpha})",
            metadata=metrics,
        )
        artifact.add_dir(str(adapter_dir))
        wandb.log_artifact(artifact)
        print(f"  LoRA adapter uploaded to wandb as artifact 'lora-adapter-{args.model}'")

        wandb.finish()

    print(f"  Metrics saved to: {MODEL_DIR / 'training_metrics.json'}")
    print("\nDone! Run evaluate.py for before/after comparison.")


if __name__ == "__main__":
    main()
