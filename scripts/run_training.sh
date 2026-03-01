#!/bin/bash
# =============================================================================
# Run QLoRA fine-tuning
# =============================================================================
# Runs the full training pipeline with default config.
# Override hyperparameters via CLI args.

set -euo pipefail

CONFIG=${1:-"config/training_config.yaml"}

echo "======================================="
echo "Starting QLoRA Fine-Tuning"
echo "Config: ${CONFIG}"
echo "======================================="

# Log GPU info
python -c "
import torch
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
else:
    print('WARNING: No GPU detected — training will be very slow')
"

python -m src.training.train --config "${CONFIG}"

echo "Training complete! Adapter saved in outputs/"
