"""Retrieval metrics. A chunk is relevant if it contains one of the question's evidence quotes."""

import re
import unicodedata
from math import comb


def normalise(text: str) -> str:
    """Strip everything PDF extraction makes unreliable: ligatures, hyphenation, spacing, punctuation."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "", text)
    return re.sub(r"[\W_]+", "", text.lower())


def is_relevant(chunk_text: str, evidence: list[str]) -> bool:
    haystack = normalise(chunk_text)
    return any(normalise(quote) in haystack for quote in evidence)


def first_relevant_rank(chunk_texts: list[str], evidence: list[str]) -> int | None:
    return next(
        (rank for rank, text in enumerate(chunk_texts, start=1) if is_relevant(text, evidence)), None
    )


def hit_rate(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr(ranks: list[int | None], k: int = 10) -> float:
    return sum(1 / r for r in ranks if r is not None and r <= k) / len(ranks)


def sign_test(fixed: int, broken: int) -> float:
    """Two-sided exact McNemar test on the questions where two systems disagree."""
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)
