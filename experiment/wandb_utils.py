"""Optional Weights & Biases integration. No-op if wandb is not installed or WANDB_API_KEY is unset."""

import os

try:
    import wandb as _wandb
except ImportError:
    _wandb = None

_active = False


def wandb_init(config: dict, device_tag: str) -> None:
    """Initialize a wandb run if wandb is available and WANDB_API_KEY is set."""
    global _active
    if _wandb is None or not os.environ.get("WANDB_API_KEY"):
        return
    _wandb.init(project="autoresearch", tags=[device_tag], config=config)
    _active = True


def wandb_log(metrics: dict, step: int | None = None) -> None:
    if _active:
        _wandb.log(metrics, step=step)


def wandb_finish() -> None:
    global _active
    if _active:
        _wandb.finish()
        _active = False
