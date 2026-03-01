"""
Prompt templates for instruction-tuning document extraction models.

Defines the input/output format for converting raw OCR text into structured
JSON extraction. Supports zero-shot, few-shot, and fine-tuning formats.
"""

from typing import Any

# =============================================================================
# System Prompt
# =============================================================================

SYSTEM_PROMPT = """You are a document extraction specialist. Given the OCR text from a receipt or invoice, extract all relevant fields into a structured JSON format.

Rules:
- Extract ONLY information present in the text. Never hallucinate or infer missing fields.
- If a field is not found, omit it from the output (do not include null values).
- Normalize dates to YYYY-MM-DD format when possible.
- Normalize currency amounts to numeric values (e.g., "$12.50" → 12.50).
- Return ONLY valid JSON with no additional text or explanation."""

# =============================================================================
# Output Schema Definition
# =============================================================================

OUTPUT_SCHEMA = """{
  "merchant": {
    "name": "string",
    "address": "string",
    "phone": "string"
  },
  "transaction": {
    "date": "YYYY-MM-DD",
    "time": "HH:MM"
  },
  "items": [
    {
      "description": "string",
      "quantity": number,
      "unit_price": number,
      "total_price": number
    }
  ],
  "totals": {
    "subtotal": number,
    "tax": number,
    "total": number,
    "payment_method": "string"
  }
}"""

# =============================================================================
# Prompt Formatters
# =============================================================================


def format_training_prompt(ocr_text: str, target_json: str) -> str:
    """
    Format a single training example for instruction fine-tuning.

    Uses Mistral's [INST] format. Adjust if using a different base model.

    Args:
        ocr_text: Raw OCR text extracted from the receipt/invoice.
        target_json: Ground-truth structured JSON string.

    Returns:
        Formatted prompt string ready for tokenization.
    """
    user_message = (
        f"Extract structured data from this receipt.\n\n"
        f"Receipt text:\n```\n{ocr_text}\n```\n\n"
        f"Output schema:\n```json\n{OUTPUT_SCHEMA}\n```\n\n"
        f"Extract the fields and return valid JSON only."
    )

    # Mistral instruct format
    prompt = (
        f"<s>[INST] {SYSTEM_PROMPT}\n\n{user_message} [/INST]"
        f"{target_json}</s>"
    )
    return prompt


def format_inference_prompt(ocr_text: str) -> str:
    """
    Format a prompt for inference (no target).

    Args:
        ocr_text: Raw OCR text from the receipt/invoice.

    Returns:
        Formatted prompt string for generation.
    """
    user_message = (
        f"Extract structured data from this receipt.\n\n"
        f"Receipt text:\n```\n{ocr_text}\n```\n\n"
        f"Output schema:\n```json\n{OUTPUT_SCHEMA}\n```\n\n"
        f"Extract the fields and return valid JSON only."
    )

    prompt = f"<s>[INST] {SYSTEM_PROMPT}\n\n{user_message} [/INST]"
    return prompt


def format_few_shot_prompt(
    ocr_text: str,
    examples: list[dict[str, str]],
) -> str:
    """
    Format a few-shot prompt with examples.

    Args:
        ocr_text: Raw OCR text for the target receipt.
        examples: List of dicts with 'ocr_text' and 'target_json' keys.

    Returns:
        Formatted few-shot prompt string.
    """
    example_block = ""
    for i, ex in enumerate(examples, 1):
        example_block += (
            f"\n--- Example {i} ---\n"
            f"Input:\n```\n{ex['ocr_text']}\n```\n"
            f"Output:\n```json\n{ex['target_json']}\n```\n"
        )

    user_message = (
        f"Extract structured data from receipts. "
        f"Here are some examples:\n{example_block}\n"
        f"--- Your Turn ---\n"
        f"Input:\n```\n{ocr_text}\n```\n\n"
        f"Output schema:\n```json\n{OUTPUT_SCHEMA}\n```\n\n"
        f"Extract the fields and return valid JSON only."
    )

    prompt = f"<s>[INST] {SYSTEM_PROMPT}\n\n{user_message} [/INST]"
    return prompt


# =============================================================================
# CORD Dataset Field Mapping
# =============================================================================

# Maps CORD's nested annotation structure to our flat extraction schema
CORD_FIELD_MAPPING = {
    "menu.nm": "items.description",
    "menu.num": "items.quantity",
    "menu.unitprice": "items.unit_price",
    "menu.price": "items.total_price",
    "menu.cnt": "items.quantity",
    "sub_total.subtotal_price": "totals.subtotal",
    "total.total_price": "totals.total",
    "total.cashprice": "totals.payment_amount",
    "total.changeprice": "totals.change",
    "total.menutype_cnt": "totals.item_count",
    "total.menuqty_cnt": "totals.quantity_count",
}


def cord_annotation_to_target(annotation: dict[str, Any]) -> dict[str, Any]:
    """
    Convert CORD's annotation format to our target JSON schema.

    CORD annotations are deeply nested. This function flattens them
    into our standardized extraction schema.

    Args:
        annotation: Raw CORD annotation dict from the dataset.

    Returns:
        Structured dict matching our OUTPUT_SCHEMA.
    """
    result: dict[str, Any] = {}
    items: list[dict[str, Any]] = []
    current_item: dict[str, Any] = {}

    gt = annotation.get("gt_parse", annotation)

    for category_name, category_items in gt.items():
        if not isinstance(category_items, list):
            continue

        for item in category_items:
            if not isinstance(item, dict):
                continue

            for field_name, field_value in item.items():
                full_key = f"{category_name}.{field_name}"

                if isinstance(field_value, dict):
                    text = field_value.get("text", str(field_value))
                elif isinstance(field_value, list):
                    # Handle list of text spans
                    text = " ".join(
                        v.get("text", str(v)) if isinstance(v, dict) else str(v)
                        for v in field_value
                    )
                else:
                    text = str(field_value)

                text = text.strip()
                if not text:
                    continue

                # Map CORD fields to our schema
                if category_name == "menu":
                    if field_name == "nm":
                        if current_item and "description" in current_item:
                            items.append(current_item)
                            current_item = {}
                        current_item["description"] = text
                    elif field_name in ("num", "cnt"):
                        current_item["quantity"] = _parse_number(text)
                    elif field_name == "unitprice":
                        current_item["unit_price"] = _parse_number(text)
                    elif field_name == "price":
                        current_item["total_price"] = _parse_number(text)

                elif category_name == "sub_total":
                    result.setdefault("totals", {})
                    if field_name == "subtotal_price":
                        result["totals"]["subtotal"] = _parse_number(text)

                elif category_name == "total":
                    result.setdefault("totals", {})
                    if field_name == "total_price":
                        result["totals"]["total"] = _parse_number(text)
                    elif field_name == "cashprice":
                        result["totals"]["payment_amount"] = _parse_number(text)
                    elif field_name == "changeprice":
                        result["totals"]["change"] = _parse_number(text)

    # Flush last item
    if current_item:
        items.append(current_item)

    if items:
        result["items"] = items

    return result


def _parse_number(text: str) -> float | str:
    """Attempt to parse a numeric value from text."""
    cleaned = text.replace(",", "").replace("$", "").replace("€", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return text
