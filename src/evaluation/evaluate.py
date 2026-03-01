"""
Evaluation harness for the fine-tuned LoRA model.

Loads the base model + LoRA adapter, runs inference on the test set,
computes metrics, and produces detailed error analysis.

Usage:
    python -m src.evaluation.evaluate \
        --model mistralai/Mistral-7B-Instruct-v0.3 \
        --adapter_path outputs/final \
        --num_samples 200 \
        --output_dir results/finetuned
"""

import argparse
import json
import logging
import os
from collections import Counter

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.data.dataset import load_cord_dataset
from src.data.prompt_templates import format_inference_prompt
from src.evaluation.baseline import generate_predictions
from src.evaluation.metrics import (
    ExtractionMetrics,
    compute_extraction_metrics,
    flatten_dict,
    safe_parse_json,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_finetuned_model(
    base_model_name: str,
    adapter_path: str,
) -> tuple:
    """
    Load base model with LoRA adapter merged.

    Args:
        base_model_name: HuggingFace model identifier.
        adapter_path: Path to saved LoRA adapter.

    Returns:
        Tuple of (model, tokenizer).
    """
    logger.info(f"Loading base model: {base_model_name}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    logger.info(f"Loading LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)

    return model, tokenizer


def run_error_analysis(
    predictions: list[str],
    references: list[str],
    test_data,
) -> dict:
    """
    Detailed error analysis categorizing failure modes.

    Returns a structured error report for debugging and improvement.
    """
    errors = {
        "json_parse_failures": [],
        "field_hallucinations": [],
        "field_omissions": [],
        "value_mismatches": [],
        "field_type_breakdown": Counter(),
    }

    for i, (pred_str, ref_str) in enumerate(zip(predictions, references)):
        pred_dict = safe_parse_json(pred_str)
        ref_dict = safe_parse_json(ref_str)

        if ref_dict is None:
            continue

        if pred_dict is None:
            errors["json_parse_failures"].append(
                {
                    "index": i,
                    "raw_output": pred_str[:500],
                    "ocr_text": test_data[i]["ocr_text"][:200],
                }
            )
            continue

        pred_fields = flatten_dict(pred_dict)
        ref_fields = flatten_dict(ref_dict)

        # Hallucinations: in pred but not in ref
        for field_name in set(pred_fields.keys()) - set(ref_fields.keys()):
            field_type = field_name.split(".")[0]
            errors["field_hallucinations"].append(
                {
                    "index": i,
                    "field": field_name,
                    "hallucinated_value": pred_fields[field_name],
                }
            )
            errors["field_type_breakdown"][f"hallucination_{field_type}"] += 1

        # Omissions: in ref but not in pred
        for field_name in set(ref_fields.keys()) - set(pred_fields.keys()):
            field_type = field_name.split(".")[0]
            errors["field_omissions"].append(
                {
                    "index": i,
                    "field": field_name,
                    "expected_value": ref_fields[field_name],
                }
            )
            errors["field_type_breakdown"][f"omission_{field_type}"] += 1

        # Mismatches: both present but different values
        for field_name in set(pred_fields.keys()) & set(ref_fields.keys()):
            pred_val = pred_fields[field_name]
            ref_val = ref_fields[field_name]
            if pred_val.strip().lower() != ref_val.strip().lower():
                field_type = field_name.split(".")[0]
                errors["value_mismatches"].append(
                    {
                        "index": i,
                        "field": field_name,
                        "predicted": pred_val,
                        "expected": ref_val,
                    }
                )
                errors["field_type_breakdown"][f"mismatch_{field_type}"] += 1

    # Convert Counter to dict for JSON serialization
    errors["field_type_breakdown"] = dict(errors["field_type_breakdown"])

    # Summary stats
    errors["summary"] = {
        "total_json_failures": len(errors["json_parse_failures"]),
        "total_hallucinations": len(errors["field_hallucinations"]),
        "total_omissions": len(errors["field_omissions"]),
        "total_mismatches": len(errors["value_mismatches"]),
    }

    return errors


def run_evaluation(
    base_model_name: str,
    adapter_path: str,
    num_samples: int = 200,
    output_dir: str = "results/finetuned",
    max_new_tokens: int = 512,
) -> ExtractionMetrics:
    """
    Full evaluation pipeline for the fine-tuned model.

    Args:
        base_model_name: Base model identifier.
        adapter_path: Path to LoRA adapter checkpoint.
        num_samples: Number of test samples.
        output_dir: Output directory for results.
        max_new_tokens: Max generation length.

    Returns:
        ExtractionMetrics object.
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- Load model ---
    model, tokenizer = load_finetuned_model(base_model_name, adapter_path)

    # --- Load data ---
    dataset = load_cord_dataset(max_test_samples=num_samples)
    test_data = dataset["test"]

    references = [sample["target_json"] for sample in test_data]

    # --- Generate predictions ---
    logger.info(f"Generating predictions for {len(test_data)} test samples...")
    prompts = [
        format_inference_prompt(sample["ocr_text"]) for sample in test_data
    ]

    predictions = generate_predictions(
        model,
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
    )

    # --- Compute metrics ---
    metrics = compute_extraction_metrics(predictions, references)
    logger.info("Fine-tuned model results:")
    logger.info(metrics.summary())

    # --- Error analysis ---
    logger.info("Running error analysis...")
    errors = run_error_analysis(predictions, references, test_data)

    # --- Save everything ---
    # Metrics
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)

    # Predictions
    predictions_path = os.path.join(output_dir, "predictions.json")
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
    with open(predictions_path, "w") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    # Error analysis
    errors_path = os.path.join(output_dir, "error_analysis.json")
    with open(errors_path, "w") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)

    # Summary report
    report_path = os.path.join(output_dir, "report.txt")
    with open(report_path, "w") as f:
        f.write(metrics.summary())
        f.write("\n\nError Analysis Summary:\n")
        f.write(json.dumps(errors["summary"], indent=2))
        f.write("\n\nField Type Breakdown:\n")
        f.write(json.dumps(errors["field_type_breakdown"], indent=2))

    logger.info(f"All results saved to {output_dir}")
    return metrics


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned LoRA model"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mistralai/Mistral-7B-Instruct-v0.3",
        help="Base model name",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Path to LoRA adapter checkpoint",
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
        default="results/finetuned",
        help="Output directory",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum new tokens to generate",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_evaluation(
        base_model_name=args.model,
        adapter_path=args.adapter_path,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
