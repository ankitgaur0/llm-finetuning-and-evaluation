"""Metric computation utilities."""

from typing import Dict, List


def compute_metrics(predictions: List[str], references: List[str]) -> Dict:
    """Compute evaluation metrics."""
    return {"total": len(predictions), "matches": sum(p == r for p, r in zip(predictions, references))}
