"""Base reward model interface."""

from abc import ABC, abstractmethod


class BaseReward(ABC):
    """Abstract base class for reward models."""

    @abstractmethod
    def score(self, text: str, metadata: dict = None) -> float:
        """Score a single text."""
        pass

    def score_batch(self, texts: list[str], metadata: list[dict] = None) -> list[float]:
        """Score a batch of texts."""
        return [self.score(text, metadata[i] if metadata else None) for i, text in enumerate(texts)]
