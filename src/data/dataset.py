"""
Dataset loading and preprocessing for CORD receipt extraction.

Handles loading the CORD v2 dataset from HuggingFace, extracting OCR text
from images, converting annotations to our target schema, and formatting
examples for instruction fine-tuning.
"""

import json
import logging
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset

from src.data.prompt_templates import (
    cord_annotation_to_target,
    format_inference_prompt,
    format_training_prompt,
)

logger = logging.getLogger(__name__)


def load_cord_dataset(
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> DatasetDict:
    """
    Load and preprocess the CORD v2 dataset.

    Args:
        max_train_samples: Limit training samples (for debugging).
        max_val_samples: Limit validation samples.
        max_test_samples: Limit test samples.

    Returns:
        DatasetDict with 'train', 'validation', and 'test' splits,
        each containing 'ocr_text', 'target_json', 'prompt', and
        'raw_annotation' columns.
    """
    logger.info("Loading CORD v2 dataset from HuggingFace...")
    raw_dataset = load_dataset("naver-clova-ix/cord-v2")

    processed_splits = {}
    limits = {
        "train": max_train_samples,
        "validation": max_val_samples,
        "test": max_test_samples,
    }

    for split_name, split_data in raw_dataset.items():
        limit = limits.get(split_name)
        if limit is not None:
            split_data = split_data.select(range(min(limit, len(split_data))))

        logger.info(f"Processing {split_name} split: {len(split_data)} samples")
        processed = split_data.map(
            _process_cord_example,
            remove_columns=split_data.column_names,
            desc=f"Processing {split_name}",
        )

        # Filter out examples where processing failed
        initial_count = len(processed)
        processed = processed.filter(lambda x: x["ocr_text"] is not None)
        filtered_count = initial_count - len(processed)
        if filtered_count > 0:
            logger.warning(
                f"Filtered {filtered_count} examples from {split_name} "
                f"due to processing errors"
            )

        processed_splits[split_name] = processed

    return DatasetDict(processed_splits)


def _process_cord_example(example: dict[str, Any]) -> dict[str, Any]:
    """
    Process a single CORD dataset example.

    Extracts OCR text from the ground truth annotations and converts
    the structured labels to our target JSON format.

    Args:
        example: Raw CORD dataset row.

    Returns:
        Dict with 'ocr_text', 'target_json', 'prompt' keys.
    """
    try:
        # CORD stores ground truth as a JSON string
        ground_truth = json.loads(example.get("ground_truth", "{}"))
        gt_parse = ground_truth.get("gt_parse", {})

        # Extract OCR text from all annotated text spans
        ocr_text = _extract_ocr_text(gt_parse)

        # Convert annotation to our target schema
        target_dict = cord_annotation_to_target(gt_parse)
        target_json = json.dumps(target_dict, indent=2, ensure_ascii=False)

        # Format as training prompt
        prompt = format_training_prompt(ocr_text, target_json)
        inference_prompt = format_inference_prompt(ocr_text)

        return {
            "ocr_text": ocr_text,
            "target_json": target_json,
            "target_dict": json.dumps(target_dict),
            "prompt": prompt,
            "inference_prompt": inference_prompt,
            "raw_annotation": json.dumps(gt_parse),
        }
    except Exception as e:
        logger.error(f"Error processing example: {e}")
        return {
            "ocr_text": None,
            "target_json": None,
            "target_dict": None,
            "prompt": None,
            "inference_prompt": None,
            "raw_annotation": None,
        }


def _extract_ocr_text(gt_parse: dict[str, Any]) -> str:
    """
    Extract readable OCR text from CORD ground truth annotations.

    Reconstructs a plausible receipt text from the structured annotations,
    preserving the general layout and content.

    Args:
        gt_parse: CORD ground truth parse dict.

    Returns:
        Reconstructed OCR text string.
    """
    text_lines = []

    for category_name, category_items in gt_parse.items():
        if not isinstance(category_items, list):
            continue

        for item in category_items:
            if not isinstance(item, dict):
                continue

            line_parts = []
            for field_name, field_value in item.items():
                text = _extract_text_value(field_value)
                if text:
                    line_parts.append(text)

            if line_parts:
                text_lines.append(" ".join(line_parts))

    return "\n".join(text_lines)


def _extract_text_value(value: Any) -> str:
    """Extract text from various CORD annotation value formats."""
    if isinstance(value, str):
        return value.strip()
    elif isinstance(value, dict):
        return value.get("text", "").strip()
    elif isinstance(value, list):
        parts = []
        for v in value:
            if isinstance(v, dict):
                parts.append(v.get("text", ""))
            elif isinstance(v, str):
                parts.append(v)
        return " ".join(p.strip() for p in parts if p.strip())
    return ""


def prepare_tokenized_dataset(
    dataset: Dataset,
    tokenizer: Any,
    max_length: int = 1024,
) -> Dataset:
    """
    Tokenize dataset for training.

    Args:
        dataset: Processed dataset with 'prompt' column.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length.

    Returns:
        Tokenized dataset ready for the Trainer.
    """

    def tokenize_function(examples):
        tokenized = tokenizer(
            examples["prompt"],
            truncation=True,
            max_length=max_length,
            padding=False,  # Dynamic padding in data collator
        )
        # For causal LM, labels = input_ids
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    return tokenized


# =============================================================================
# Few-shot example selection
# =============================================================================


def select_few_shot_examples(
    dataset: Dataset,
    n: int = 3,
    seed: int = 42,
) -> list[dict[str, str]]:
    """
    Select diverse few-shot examples from the training set.

    Picks examples with varying numbers of line items and total amounts
    to demonstrate the range of expected outputs.

    Args:
        dataset: Training dataset.
        n: Number of examples to select.
        seed: Random seed for reproducibility.

    Returns:
        List of dicts with 'ocr_text' and 'target_json' keys.
    """
    import random

    random.seed(seed)

    # Simple strategy: pick examples with different numbers of items
    examples_by_complexity = {"simple": [], "medium": [], "complex": []}

    for i in range(len(dataset)):
        try:
            target = json.loads(dataset[i]["target_dict"])
            num_items = len(target.get("items", []))
            if num_items <= 2:
                examples_by_complexity["simple"].append(i)
            elif num_items <= 5:
                examples_by_complexity["medium"].append(i)
            else:
                examples_by_complexity["complex"].append(i)
        except (json.JSONDecodeError, KeyError):
            continue

    selected = []
    for category in ["simple", "medium", "complex"]:
        indices = examples_by_complexity[category]
        if indices and len(selected) < n:
            idx = random.choice(indices)
            selected.append(
                {
                    "ocr_text": dataset[idx]["ocr_text"],
                    "target_json": dataset[idx]["target_json"],
                }
            )

    # Fill remaining slots randomly if needed
    all_indices = list(range(len(dataset)))
    while len(selected) < n:
        idx = random.choice(all_indices)
        selected.append(
            {
                "ocr_text": dataset[idx]["ocr_text"],
                "target_json": dataset[idx]["target_json"],
            }
        )

    return selected[:n]
