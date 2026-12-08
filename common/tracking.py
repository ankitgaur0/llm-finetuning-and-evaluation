"""Run folders: runs/<project>/<timestamp>_<name>/ with config snapshot, git hash, metrics."""

import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


class RunTracker:
    def __init__(self, project: str, name: str = "run", base_dir: str | Path = "runs"):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(base_dir) / project / f"{stamp}_{name}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics: dict[str, Any] = {}
        self.history: dict[str, list[dict[str, float]]] = {}

    def save_config(self, config: dict[str, Any]) -> None:
        (self.run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))

    def save_git_info(self) -> None:
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        except (subprocess.CalledProcessError, FileNotFoundError):
            commit, dirty = "unknown", True
        (self.run_dir / "git_commit.txt").write_text(f"{commit}{' (dirty)' if dirty else ''}\n")

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        series = self.history.setdefault(key, [])
        series.append({"step": len(series) if step is None else step, "value": float(value)})
        self.metrics[key] = float(value)
        self.save_metrics()

    def update(self, values: dict[str, Any]) -> None:
        self.metrics.update(values)
        self.save_metrics()

    def save_metrics(self) -> None:
        payload = {"final": self.metrics, "history": self.history}
        (self.run_dir / "metrics.json").write_text(json.dumps(payload, indent=2, default=str))

    def __str__(self) -> str:
        return str(self.run_dir)
