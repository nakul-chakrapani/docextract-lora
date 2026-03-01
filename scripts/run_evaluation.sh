#!/bin/bash
# =============================================================================
# Run evaluation on fine-tuned model
# =============================================================================

set -euo pipefail

MODEL=${1:-"mistralai/Mistral-7B-Instruct-v0.3"}
ADAPTER_PATH=${2:-"outputs/final"}
NUM_SAMPLES=${3:-200}
OUTPUT_DIR="results/finetuned"

echo "======================================="
echo "Evaluating Fine-Tuned Model"
echo "Base Model: ${MODEL}"
echo "Adapter: ${ADAPTER_PATH}"
echo "Samples: ${NUM_SAMPLES}"
echo "Output: ${OUTPUT_DIR}"
echo "======================================="

python -m src.evaluation.evaluate \
    --model "${MODEL}" \
    --adapter_path "${ADAPTER_PATH}" \
    --num_samples "${NUM_SAMPLES}" \
    --output_dir "${OUTPUT_DIR}"

echo ""
echo "Evaluation complete! Results in ${OUTPUT_DIR}/"
echo "Key files:"
echo "  - ${OUTPUT_DIR}/metrics.json"
echo "  - ${OUTPUT_DIR}/error_analysis.json"
echo "  - ${OUTPUT_DIR}/report.txt"
