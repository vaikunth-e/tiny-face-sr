"""Commands for training"""

from pathlib import Path


def register(sub):
    """Register arguments without importing numerical or camera runtimes"""
    train = sub.add_parser("train")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--manifest", required=True, type=Path)
    train.add_argument("--data-root", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--device", default="cuda")
    train.add_argument("--stop-at", type=int)


def handle(a):
    """Run the selected operation and return its process exit status"""
    from tinysr.training.engine import train

    train(a.config, a.manifest, a.data_root, a.output, a.device, a.stop_at)
    return 0
