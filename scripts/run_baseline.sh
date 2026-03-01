#!/bin/bash
# =============================================================================
# Run baseline evaluation (zero-shot + few-shot)
# =============================================================================
# Run this FIRST to establish baselines before fine-tuning.

set -euo pipefail

MODEL=${1:-"mistralai/Mistral-7B-Instruct-v0.3"}
NUM_SAMPLES=${2:-200}
OUTPUT_DIR="results/baselines"

echo "======================================="
echo "Running Baseline Evaluation"
echo "Model: ${MODEL}"
echo "Samples: ${NUM_SAMPLES}"
echo "Output: ${OUTPUT_DIR}"
echo "======================================="

python -m src.evaluation.baseline \
    --model "${MODEL}" \
    --num_samples "${NUM_SAMPLES}" \
    --output_dir "${OUTPUT_DIR}" \
    --few_shot_n 3

echo "Baselines complete! Results in ${OUTPUT_DIR}/"
