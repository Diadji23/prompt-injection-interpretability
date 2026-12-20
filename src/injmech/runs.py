"""Run folders: each run saves its config, its environment and the commit it ran from."""

import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch
import transformers


def git(*args) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def new_run(step: str, split: str, cfg: dict) -> Path:
    """Create results/<step>/<split>-<time>/ with config.json and env.json."""
    run = Path("results") / step / f"{split}-{time.strftime('%Y%m%d-%H%M%S')}"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    (run / "env.json").write_text(json.dumps(dict(
        python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
        transformers=transformers.__version__, transformer_lens=version("transformer_lens"),
        device="cuda" if torch.cuda.is_available() else "cpu",
        git_commit=git("rev-parse", "HEAD"),
        git_dirty=bool(git("status", "--porcelain", "--untracked-files=no"))), indent=2))
    return run
