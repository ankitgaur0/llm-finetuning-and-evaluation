"""Experiment tracking and run management."""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class RunTracker:
    """Track experiment runs with configs, git info, and metrics."""

    def __init__(self, base_dir: str = "./runs", project_name: str = "default"):
        self.base_dir = Path(base_dir)
        self.project_name = project_name
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.base_dir / project_name / self.timestamp
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_file = self.run_dir / "metrics.json"
        self.config_file = self.run_dir / "config.json"
        self.metrics: Dict[str, Any] = {}

    def save_config(self, config: Dict[str, Any]) -> None:
        """Save config snapshot."""
        with open(self.config_file, "w") as f:
            json.dump(config, f, indent=2)

    def save_git_info(self) -> None:
        """Save git commit hash and status."""
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=self.run_dir.parent.parent
            ).decode().strip()
            with open(self.run_dir / "git_commit.txt", "w") as f:
                f.write(commit)
        except Exception:
            pass

    def log_metric(self, key: str, value: float, step: Optional[int] = None) -> None:
        """Log a metric value."""
        if key not in self.metrics:
            self.metrics[key] = []
        self.metrics[key].append({"value": value, "step": step or len(self.metrics[key])})
        self.save_metrics()

    def save_metrics(self) -> None:
        """Save metrics to JSON file."""
        with open(self.metrics_file, "w") as f:
            json.dump(self.metrics, f, indent=2)

    def __str__(self) -> str:
        return str(self.run_dir)
