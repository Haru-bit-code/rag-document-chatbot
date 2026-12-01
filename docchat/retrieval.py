"""Dense, BM25 and hybrid retrieval with optional cross-encoder reranking."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from docchat.loader import Chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TOP_K = 4  # passages sent to the LLM
CANDIDATES = 20  # taken from each retriever, and the most the reranker sees
RRF_K = 60  # constant from the original Reciprocal Rank Fusion paper

MODES = ("dense", "bm25", "hybrid")

STOPWORDS = frozenset(
    "a an and are as at be been but by can do does for from had has have how in is it "
    "its of on or that the their these this those to was were what when where which "
    "who why will with".split()
)

# texts -> (n, dim) array of embeddings
Embedder = Callable[[list[str]], np.ndarray]
# (query, texts) -> one relevance score per text
Reranker = Callable[[str, list[str]], Sequence[float]]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, with PDF ligatures and line-break hyphens repaired."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge ranked ID lists. Uses ranks only, so the score scales never need matching."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def _unit(vectors: np.ndarray) -> np.ndarray:
    vectors = np.ascontiguousarray(vectors, dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


class Retriever:
    """An in-memory index over one document. Nothing is written to disk."""

    def __init__(self, chunks: list[Chunk], embed: Embedder, rerank: Reranker | None = None):
        if not chunks:
            raise ValueError("Cannot index an empty document.")
        self.chunks = chunks
        self._embed = embed
        self._rerank = rerank
        vectors = _unit(embed([c.text for c in chunks]))
        self._dense = faiss.IndexFlatIP(vectors.shape[1])  # cosine on unit vectors
        self._dense.add(vectors)
        tokens = [tokenize(c.text) for c in chunks]
        # BM25Okapi divides by the average length, so guard the all-empty case
        self._bm25 = BM25Okapi(tokens) if any(tokens) else None

    def _dense_ranking(self, query: str, n: int) -> list[tuple[int, float]]:
        scores, ids = self._dense.search(_unit(self._embed([query])), min(n, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]

    def _bm25_ranking(self, query: str, n: int) -> list[tuple[int, float]]:
        terms = tokenize(query)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        order = np.argsort(-scores, kind="stable")[:n]
        wanted = set(terms)
        # Keep chunks that share a term. (A score filter would be wrong: BM25Okapi
        # can score a matching term at zero in very small documents.)
        return [
            (int(i), float(scores[i])) for i in order if wanted & self._bm25.doc_freqs[i].keys()
        ]

    def search(self, query: str, k: int = TOP_K, mode: str = "hybrid", rerank: bool = True) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        use_reranker = rerank and self._rerank is not None
        pool = max(CANDIDATES, k)

        if mode == "dense":
            ranked = self._dense_ranking(query, pool)
        elif mode == "bm25":
            ranked = self._bm25_ranking(query, pool)
        else:
            ranked = reciprocal_rank_fusion(
                [
                    [i for i, _ in self._dense_ranking(query, pool)],
                    [i for i, _ in self._bm25_ranking(query, pool)],
                ]
            )[:pool]

        if use_reranker and ranked:
            ids = [i for i, _ in ranked]
            scores = self._rerank(query, [self.chunks[i].text for i in ids])
            ranked = sorted(zip(ids, map(float, scores)), key=lambda pair: -pair[1])

        return [Hit(self.chunks[i], s) for i, s in ranked[:k]]


def load_embedder(name: str = EMBED_MODEL) -> Embedder:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name)
    return lambda texts: model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def load_reranker(name: str = RERANK_MODEL) -> Reranker:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(name)
    return lambda query, texts: model.predict([(query, t) for t in texts], show_progress_bar=False)
