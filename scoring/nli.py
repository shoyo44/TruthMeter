"""Pluggable NLI scorer interface (DeBERTa-v3-NLI lazy backend + mock/callable wrapper)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Sequence, Tuple


@dataclass(frozen=True)
class NLIScores:
    """Three-way NLI probability distribution."""

    entailment: float
    neutral: float
    contradiction: float


class NLIScorer(ABC):
    """Abstract interface for premise -> hypothesis NLI probability scoring."""

    @abstractmethod
    def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
        """Score a single (premise, hypothesis) pair."""

    def score_batch(self, pairs: Sequence[Tuple[str, str]]) -> list[NLIScores]:
        """Score a batch of (premise, hypothesis) pairs."""
        return [self.score_pair(p, h) for p, h in pairs]


class CallableNLIScorer(NLIScorer):
    """Lightweight NLI wrapper backed by a user-supplied callable (for unit tests/caches)."""

    def __init__(self, fn: Callable[[str, str], NLIScores]) -> None:
        self._fn = fn

    def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
        return self._fn(premise, hypothesis)


class DeBERTaNLIScorer(NLIScorer):
    """Lazy-loading HuggingFace DeBERTa-v3-NLI cross-encoder scorer."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._tokenizer = None
        self._model = None
        self._label_idx: dict[str, int] = {}

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device)
        self._model.eval()
        id2label = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}
        for idx, name in id2label.items():
            if "entail" in name:
                self._label_idx["entailment"] = idx
            elif "contra" in name:
                self._label_idx["contradiction"] = idx
            elif "neutral" in name:
                self._label_idx["neutral"] = idx
        if len(self._label_idx) != 3:
            raise ValueError(f"Could not map 3-way NLI labels from {id2label}.")
        self._torch = torch

    def score_pair(self, premise: str, hypothesis: str) -> NLIScores:
        return self.score_batch([(premise, hypothesis)])[0]

    def score_batch(self, pairs: Sequence[Tuple[str, str]]) -> list[NLIScores]:
        if not pairs:
            return []
        self._load()
        assert self._tokenizer is not None and self._model is not None
        torch = self._torch
        out: list[NLIScores] = []
        e_idx = self._label_idx["entailment"]
        n_idx = self._label_idx["neutral"]
        c_idx = self._label_idx["contradiction"]

        for start in range(0, len(pairs), self.batch_size):
            chunk = pairs[start : start + self.batch_size]
            premises = [p for p, _ in chunk]
            hypotheses = [h for _, h in chunk]
            enc = self._tokenizer(
                premises,
                hypotheses,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for row in probs:
                out.append(
                    NLIScores(
                        entailment=float(row[e_idx]),
                        neutral=float(row[n_idx]),
                        contradiction=float(row[c_idx]),
                    )
                )
        return out
