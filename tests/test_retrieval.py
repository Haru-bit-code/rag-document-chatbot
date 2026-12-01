"""Fast tests with stand-in models, so CI downloads no model weights."""

import numpy as np
import pytest

from docchat.loader import Chunk, chunk_pages, load_pdf, readable
from docchat.retrieval import Retriever, reciprocal_rank_fusion, tokenize

TEXTS = [
    "The cat sat on the mat.",
    "Grant number ST/T00679X/1 funded the work.",
    "Dogs enjoy long walks in the park.",
    "A kitten is a young cat.",
]
CHUNKS = [Chunk(id=i, page=i + 1, text=t) for i, t in enumerate(TEXTS)]


def fake_embed(texts):
    """Two dimensions: how cat-like and how dog-like a text is."""
    return np.array(
        [[("cat" in t.lower()) + ("kitten" in t.lower()) + 0.01, ("dog" in t.lower()) + 0.01] for t in texts]
    )


def test_tokenize_repairs_ligatures_hyphens_and_drops_stopwords():
    assert tokenize("The ﬁeld is incom-\npatible") == ["field", "incompatible"]


def test_readable_unwraps_lines_without_losing_hyphens():
    assert readable("grant TARISTU24-\nTK3 and\nsimulation-\ncalibrated") == (
        "grant TARISTU24-TK3 and simulation-calibrated"
    )
    assert readable("a dash -\nthen text") == "a dash - then text"


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 4, 1]])
    assert [i for i, _ in fused][:2] == [2, 1]
    assert {i for i, _ in fused} == {1, 2, 3, 4}


def test_bm25_finds_an_exact_identifier():
    hits = Retriever(CHUNKS, fake_embed).search("ST/T00679X/1", mode="bm25")
    assert [h.chunk.id for h in hits] == [1]


def test_bm25_returns_nothing_without_a_shared_term():
    assert Retriever(CHUNKS, fake_embed).search("zebra", mode="bm25") == []


def test_dense_uses_the_embeddings():
    hits = Retriever(CHUNKS, fake_embed).search("dog", k=1, mode="dense")
    assert hits[0].chunk.id == 2


def test_hybrid_has_no_duplicates_and_respects_k():
    ids = [h.chunk.id for h in Retriever(CHUNKS, fake_embed).search("cat", k=3)]
    assert len(ids) == len(set(ids)) == 3


def test_reranker_sets_the_final_order_and_can_be_turned_off():
    prefer_dogs = lambda query, texts: [float("Dogs" in t) for t in texts]
    index = Retriever(CHUNKS, fake_embed, prefer_dogs)
    assert index.search("cat", k=1)[0].chunk.id == 2
    assert index.search("cat", k=1, rerank=False)[0].chunk.id != 2


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        Retriever([], fake_embed)
    with pytest.raises(ValueError):
        Retriever(CHUNKS, fake_embed).search("cat", mode="magic")


def test_chunks_keep_one_based_page_numbers():
    chunks = chunk_pages(["first page", "", "third page"])
    assert [(c.id, c.page) for c in chunks] == [(0, 1), (1, 3)]


def test_pdf_without_text_is_rejected():
    from io import BytesIO

    from pypdf import PdfWriter

    writer, buffer = PdfWriter(), BytesIO()
    writer.add_blank_page(width=200, height=200)
    writer.write(buffer)
    with pytest.raises(ValueError, match="OCR"):
        load_pdf(buffer.getvalue())
