"""
Baseline evaluation: zero-shot and few-shot performance.

Establishes baselines before fine-tuning to quantify the impact of LoRA.
This is critical for the project narrative — you need to show WHERE the
base model fails and HOW fine-tuning fixes it.

Usage:
    python -m src.evaluation.baseline \
        --model mistralai/Mistral-7B-Instruct-v0.3 \
        --num_samples 200 \
        --output_dir results/baselines
"""

import argparse
import json
import logging
import os
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.data.dataset import load_cord_dataset, select_few_shot_examples
from src.data.prompt_templates import format_few_shot_prompt, format_inference_prompt
from src.evaluation.metrics import ExtractionMetrics, compute_extraction_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def generate_predictions(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    batch_size: int = 1,
) -> list[str]:
    """
    Generate model predictions for a list of prompts.

    Args:
        model: HuggingFace model.
        tokenizer: HuggingFace tokenizer.
        prompts: List of formatted prompt strings.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature (low for deterministic).
        batch_size: Inference batch size.

    Returns:
        List of generated text strings.
    """
    predictions = []
    model.eval()

    for i in tqdm(range(0, len(prompts), batch_size), desc="Generating"):
        batch_prompts = prompts[i : i + batch_size]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode only the generated part (exclude input)
        for j, output in enumerate(outputs):
            input_length = inputs["input_ids"][j].shape[0]
            generated_tokens = output[input_length:]
            generated_text = tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            )
            predictions.append(generated_text.strip())

    return predictions


def run_baseline_evaluation(
    model_name: str,
    num_samples: int = 200,
    output_dir: str = "results/baselines",
    few_shot_n: int = 3,
) -> dict[str, ExtractionMetrics]:
    """
    Run zero-shot and few-shot baselines.

    Args:
        model_name: HuggingFace model identifier.
        num_samples: Number of test samples to evaluate.
        output_dir: Where to save results.
        few_shot_n: Number of few-shot examples.

    Returns:
        Dict mapping approach name to ExtractionMetrics.
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- Load model (quantized for efficiency) ---
    logger.info(f"Loading model: {model_name}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # --- Load data ---
    dataset = load_cord_dataset(
        max_test_samples=num_samples,
        max_train_samples=100,  # Only need a few for few-shot selection
    )
    test_data = dataset["test"]
    train_data = dataset["train"]

    references = [sample["target_json"] for sample in test_data]
    results = {}

    # ===================
    # Zero-Shot Baseline
    # ===================
    logger.info("Running zero-shot baseline...")
    zero_shot_prompts = [
        format_inference_prompt(sample["ocr_text"]) for sample in test_data
    ]

    zero_shot_predictions = generate_predictions(
        model, tokenizer, zero_shot_prompts
    )

    zero_shot_metrics = compute_extraction_metrics(
        zero_shot_predictions, references
    )
    results["zero_shot"] = zero_shot_metrics

    logger.info("Zero-shot results:")
    logger.info(zero_shot_metrics.summary())

    # Save predictions for error analysis
    _save_predictions(
        zero_shot_predictions,
        references,
        test_data,
        os.path.join(output_dir, "zero_shot_predictions.json"),
    )

    # ===================
    # Few-Shot Baseline
    # ===================
    logger.info(f"Running {few_shot_n}-shot baseline...")
    few_shot_examples = select_few_shot_examples(train_data, n=few_shot_n)

    few_shot_prompts = [
        format_few_shot_prompt(sample["ocr_text"], few_shot_examples)
        for sample in test_data
    ]

    few_shot_predictions = generate_predictions(
        model, tokenizer, few_shot_prompts
    )

    few_shot_metrics = compute_extraction_metrics(
        few_shot_predictions, references
    )
    results["few_shot"] = few_shot_metrics

    logger.info(f"{few_shot_n}-shot results:")
    logger.info(few_shot_metrics.summary())

    _save_predictions(
        few_shot_predictions,
        references,
        test_data,
        os.path.join(output_dir, "few_shot_predictions.json"),
    )

    # ===================
    # Comparison Summary
    # ===================
    summary = {
        "model": model_name,
        "num_samples": num_samples,
        "zero_shot": zero_shot_metrics.to_dict(),
        "few_shot": few_shot_metrics.to_dict(),
    }

    summary_path = os.path.join(output_dir, "baseline_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Baseline summary saved to {summary_path}")

    return results


def _save_predictions(
    predictions: list[str],
    references: list[str],
    test_data,
    output_path: str,
) -> None:
    """Save predictions with context for error analysis."""
    records = []
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        records.append(
            {
                "index": i,
                "ocr_text": test_data[i]["ocr_text"],
                "prediction": pred,
                "reference": ref,
            }
        )

    with open(output_path, "w") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline evaluations")
    parser.add_argument(
        "--model",
        type=str,
        default="mistralai/Mistral-7B-Instruct-v0.3",
        help="Base model to evaluate",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=200,
        help="Number of test samples",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/baselines",
        help="Output directory for results",
    )
    parser.add_argument(
        "--few_shot_n",
        type=int,
        default=3,
        help="Number of few-shot examples",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_baseline_evaluation(
        model_name=args.model,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        few_shot_n=args.few_shot_n,
    )


if __name__ == "__main__":
    main()
