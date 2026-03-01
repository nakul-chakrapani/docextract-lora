"""
Utility functions for the DocExtract-LoRA project.

Common helpers for JSON handling, logging, timing, and model info.
"""

import json
import logging
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any

import torch


def setup_logging(
    level: int = logging.INFO,
    log_file: str | None = None,
) -> logging.Logger:
    """
    Configure project-wide logging.

    Args:
        level: Logging level.
        log_file: Optional file path for log output.

    Returns:
        Configured root logger.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
    )

    return logging.getLogger()


@contextmanager
def timer(description: str = "Operation"):
    """Context manager for timing code blocks."""
    logger = logging.getLogger(__name__)
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    logger.info(f"{description} completed in {elapsed:.2f}s")


def get_gpu_memory_info() -> dict[str, float]:
    """Get current GPU memory usage in GB."""
    if not torch.cuda.is_available():
        return {"available": False}

    return {
        "available": True,
        "allocated_gb": torch.cuda.memory_allocated() / 1e9,
        "reserved_gb": torch.cuda.memory_reserved() / 1e9,
        "max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
        "total_gb": torch.cuda.get_device_properties(0).total_mem / 1e9,
        "device_name": torch.cuda.get_device_name(0),
    }


def log_gpu_memory(prefix: str = "") -> None:
    """Log current GPU memory usage."""
    logger = logging.getLogger(__name__)
    info = get_gpu_memory_info()
    if info.get("available"):
        logger.info(
            f"{prefix}GPU Memory: "
            f"{info['allocated_gb']:.1f}GB allocated / "
            f"{info['total_gb']:.1f}GB total "
            f"({info['device_name']})"
        )
    else:
        logger.info(f"{prefix}No GPU available")


def get_model_size_info(model) -> dict[str, Any]:
    """Get model parameter counts and sizes."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    # Estimate memory
    param_size_bytes = sum(
        p.numel() * p.element_size() for p in model.parameters()
    )

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_pct": 100 * trainable_params / total_params if total_params > 0 else 0,
        "param_size_mb": param_size_bytes / 1e6,
    }


def save_json(data: Any, path: str, indent: int = 2) -> None:
    """Save data as JSON with directory creation."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False, default=str)


def load_json(path: str) -> Any:
    """Load JSON file."""
    with open(path) as f:
        return json.load(f)


def ensure_dir(path: str) -> Path:
    """Create directory if it doesn't exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
