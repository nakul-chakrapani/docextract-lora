"""
QLoRA fine-tuning script for document extraction.

Loads a base LLM, applies 4-bit quantization, attaches LoRA adapters,
and fine-tunes on the CORD receipt extraction dataset.

Usage:
    python -m src.training.train --config config/training_config.yaml

    # Override specific params:
    python -m src.training.train --config config/training_config.yaml \
        --lora_r 32 --num_epochs 5 --learning_rate 1e-4
"""

import argparse
import json
import logging
import os
from pathlib import Path

import torch
import yaml
from datasets import DatasetDict
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)

from src.data.dataset import load_cord_dataset, prepare_tokenized_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================


def load_config(config_path: str) -> dict:
    """Load training configuration from YAML file."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config


def merge_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Merge CLI argument overrides into the config dict."""
    cli_mapping = {
        "lora_r": ("lora", "r"),
        "lora_alpha": ("lora", "alpha"),
        "learning_rate": ("training", "learning_rate"),
        "num_epochs": ("training", "num_epochs"),
        "batch_size": ("training", "per_device_train_batch_size"),
        "output_dir": ("training", "output_dir"),
    }

    for cli_arg, config_path in cli_mapping.items():
        value = getattr(args, cli_arg, None)
        if value is not None:
            section, key = config_path
            config[section][key] = value

    return config


# =============================================================================
# Model Setup
# =============================================================================


def setup_quantization_config(config: dict) -> BitsAndBytesConfig | None:
    """Create BitsAndBytesConfig for QLoRA quantization."""
    quant_config = config.get("quantization", {})
    if not quant_config.get("enabled", True):
        logger.info("Quantization disabled — loading full precision model")
        return None

    compute_dtype = getattr(torch, quant_config.get("compute_dtype", "bfloat16"))

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_config.get("quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=quant_config.get("double_quant", True),
    )

    logger.info(
        f"Quantization config: 4-bit {quant_config.get('quant_type', 'nf4')}, "
        f"double_quant={quant_config.get('double_quant', True)}, "
        f"compute_dtype={compute_dtype}"
    )
    return bnb_config


def load_base_model(
    model_name: str,
    bnb_config: BitsAndBytesConfig | None,
) -> tuple:
    """
    Load base model and tokenizer with optional quantization.

    Returns:
        Tuple of (model, tokenizer).
    """
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info(f"Loading model: {model_name}")
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    # Prepare for k-bit training (handles gradient checkpointing etc.)
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
        )

    # Print model stats
    trainable, total = _count_parameters(model)
    logger.info(
        f"Base model loaded: {total / 1e6:.1f}M total params, "
        f"{trainable / 1e6:.1f}M trainable"
    )

    return model, tokenizer


def apply_lora(model: AutoModelForCausalLM, config: dict) -> AutoModelForCausalLM:
    """
    Apply LoRA adapters to the model.

    Args:
        model: Base model (optionally quantized).
        config: Full training config dict.

    Returns:
        PEFT model with LoRA adapters.
    """
    lora_config = config["lora"]

    peft_config = LoraConfig(
        r=lora_config["r"],
        lora_alpha=lora_config["alpha"],
        lora_dropout=lora_config["dropout"],
        target_modules=lora_config["target_modules"],
        bias=lora_config["bias"],
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, peft_config)

    # Print LoRA stats
    trainable, total = _count_parameters(model)
    pct = 100 * trainable / total
    logger.info(
        f"LoRA applied: {trainable / 1e6:.2f}M trainable / "
        f"{total / 1e6:.1f}M total ({pct:.2f}%)"
    )
    model.print_trainable_parameters()

    return model


def _count_parameters(model) -> tuple[int, int]:
    """Count trainable and total parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# =============================================================================
# Training
# =============================================================================


class LoggingCallback(TrainerCallback):
    """Custom callback for structured logging during training."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            step = state.global_step
            epoch = state.epoch or 0
            loss = logs.get("loss", logs.get("eval_loss", "N/A"))
            lr = logs.get("learning_rate", "N/A")
            logger.info(
                f"Step {step} | Epoch {epoch:.2f} | "
                f"Loss: {loss} | LR: {lr}"
            )


def create_training_args(config: dict) -> TrainingArguments:
    """Create HuggingFace TrainingArguments from config."""
    train_cfg = config["training"]
    wandb_cfg = config.get("wandb", {})

    # Set up W&B
    report_to = "wandb" if wandb_cfg.get("enabled", False) else "none"
    if wandb_cfg.get("enabled", False):
        os.environ.setdefault("WANDB_PROJECT", wandb_cfg.get("project", "docextract-lora"))
        if wandb_cfg.get("run_name"):
            os.environ["WANDB_RUN_NAME"] = wandb_cfg["run_name"]

    return TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        warmup_ratio=train_cfg["warmup_ratio"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        max_grad_norm=train_cfg["max_grad_norm"],
        logging_steps=train_cfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=train_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        load_best_model_at_end=train_cfg["load_best_model_at_end"],
        metric_for_best_model=train_cfg["metric_for_best_model"],
        greater_is_better=train_cfg["greater_is_better"],
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", True),
        seed=train_cfg["seed"],
        data_seed=train_cfg["data_seed"],
        report_to=report_to,
        remove_unused_columns=False,
        dataloader_pin_memory=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )


def train(config: dict) -> None:
    """
    Main training function.

    Orchestrates the full pipeline: load data, setup model with QLoRA,
    attach LoRA adapters, train, and save.
    """
    # --- Data ---
    dataset_cfg = config["dataset"]
    dataset = load_cord_dataset(
        max_train_samples=dataset_cfg.get("max_train_samples"),
        max_val_samples=dataset_cfg.get("max_val_samples"),
        max_test_samples=dataset_cfg.get("max_test_samples"),
    )
    logger.info(
        f"Dataset loaded — Train: {len(dataset['train'])}, "
        f"Val: {len(dataset['validation'])}, "
        f"Test: {len(dataset['test'])}"
    )

    # --- Model ---
    bnb_config = setup_quantization_config(config)
    model, tokenizer = load_base_model(config["model"]["name"], bnb_config)
    model = apply_lora(model, config)

    # --- Tokenize ---
    max_seq_length = config["model"].get("max_seq_length", 1024)
    train_dataset = prepare_tokenized_dataset(
        dataset["train"], tokenizer, max_length=max_seq_length
    )
    val_dataset = prepare_tokenized_dataset(
        dataset["validation"], tokenizer, max_length=max_seq_length
    )
    logger.info(
        f"Tokenized — Train: {len(train_dataset)}, Val: {len(val_dataset)}"
    )

    # --- Training ---
    training_args = create_training_args(config)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        max_length=max_seq_length,
        pad_to_multiple_of=8,  # Tensor core alignment
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[LoggingCallback()],
    )

    # --- Train ---
    logger.info("Starting training...")
    train_result = trainer.train()

    # --- Save ---
    output_dir = config["training"]["output_dir"]
    final_dir = os.path.join(output_dir, "final")

    logger.info(f"Saving LoRA adapter to {final_dir}")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    # Save training metrics
    metrics = train_result.metrics
    metrics_path = os.path.join(output_dir, "training_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Training metrics saved to {metrics_path}")

    # Save config for reproducibility
    config_save_path = os.path.join(output_dir, "training_config.yaml")
    with open(config_save_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    logger.info("Training complete!")
    logger.info(f"  Total steps: {train_result.global_step}")
    logger.info(f"  Final train loss: {metrics.get('train_loss', 'N/A'):.4f}")


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune an LLM with QLoRA for document extraction"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/training_config.yaml",
        help="Path to training config YAML",
    )
    # CLI overrides
    parser.add_argument("--lora_r", type=int, help="LoRA rank override")
    parser.add_argument("--lora_alpha", type=int, help="LoRA alpha override")
    parser.add_argument("--learning_rate", type=float, help="Learning rate override")
    parser.add_argument("--num_epochs", type=int, help="Number of epochs override")
    parser.add_argument("--batch_size", type=int, help="Batch size override")
    parser.add_argument("--output_dir", type=str, help="Output directory override")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    config = merge_cli_overrides(config, args)

    # Log effective config
    logger.info("Effective training configuration:")
    logger.info(json.dumps(config, indent=2, default=str))

    train(config)


if __name__ == "__main__":
    main()
