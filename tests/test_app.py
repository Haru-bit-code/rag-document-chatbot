"""Runs the real Streamlit script with stand-in models and a stand-in LLM."""

import zlib
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from docchat import generation, retrieval

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def hashed_embed(texts):
    vectors = np.zeros((len(texts), 64))
    for row, text in enumerate(texts):
        for word in retrieval.tokenize(text):
            vectors[row, zlib.crc32(word.encode()) % 64] += 1
    return vectors + 1e-3


@pytest.fixture
def app(monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(retrieval, "load_embedder", lambda: hashed_embed)
    monkeypatch.setattr(retrieval, "load_reranker", lambda: lambda q, texts: [0.0] * len(texts))
    return AppTest.from_file(APP, default_timeout=30)


def open_sample(app):
    app.run()
    next(b for b in app.button if b.label == "Try the sample paper").click().run()
    return app


def test_search_works_without_an_api_key_and_sources_persist(app):
    open_sample(app)
    app.chat_input[0].set_value("Which grant supported the UK authors?").run()
    assert not app.exception
    assert len(app.session_state.messages[-1]["sources"]) == retrieval.TOP_K
    app.run()  # sources must still be on screen after another rerun
    assert any(e.label == "Retrieved passages" for e in app.expander)


def test_answer_citations_are_checked_and_shown(app, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(generation, "stream_answer", lambda *args: iter(["Funded by STFC [S1]", "[S99]."]))
    open_sample(app)
    app.chat_input[0].set_value("Who funded the UK authors?").run()
    message = app.session_state.messages[-1]
    assert message["content"] == "Funded by STFC [S1]."
    assert message["cited"] == [1]
    assert any(e.label.startswith("Sources: S1 (p. ") for e in app.expander)


def test_a_failed_llm_request_shows_an_error_and_keeps_passages(app, monkeypatch):
    def boom(*args):
        raise RuntimeError("401 invalid key")

    monkeypatch.setenv("GROQ_API_KEY", "bad-key")
    monkeypatch.setattr(generation, "stream_answer", boom)
    open_sample(app)
    app.chat_input[0].set_value("Who funded the UK authors?").run()
    assert not app.exception
    message = app.session_state.messages[-1]
    assert "request failed" in message["content"] and message["sources"]
