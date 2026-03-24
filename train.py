"""
Autoresearch: detect platform and delegate to the appropriate training loop.
Usage: uv run train.py
"""

import os

def detect_platform():
    override = os.environ.get("AUTORESEARCH_BACKEND")
    if override:
        return override.lower()
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    try:
        import mlx.core
        return "mlx"
    except ImportError:
        pass
    return "cpu"

platform = detect_platform()
if platform in ("cuda", "cpu"):
    from experiment.cuda.training_loop import main
else:
    from experiment.mlx.training_loop import main

main()
