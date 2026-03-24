"""
Autoresearch: detect platform and delegate to the appropriate training loop.
Usage: uv run train.py
"""

import os


def load_dotenv():
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if not os.environ.get(key.strip()):
                os.environ[key.strip()] = value.strip()

load_dotenv()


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
