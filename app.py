"""DocChat: Streamlit UI."""

import os
import re
from pathlib import Path

import streamlit as st

from docchat import generation, retrieval
from docchat.loader import load_pdf

SAMPLE_PDF = Path(__file__).parent / "data" / "2604.24835v1.pdf"
SAMPLE_NAME = "Sample paper: JWST Constraints on Primordial Magnetic Fields"
MAX_MB = 10
REPO_URL = "https://github.com/Haru-bit-code/rag-document-chatbot"
LINKEDIN_URL = "https://www.linkedin.com/in/ansar-kamal-268045330/"

st.set_page_config(page_title="DocChat: RAG Chatbot", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the embedding and reranking models (first run only)...")
def models():
    return retrieval.load_embedder(), retrieval.load_reranker()


def server_api_key() -> str:
    """An optional key set by whoever hosts the app, so visitors don't need their own."""
    try:
        return st.secrets.get("GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")
    except FileNotFoundError:  # no secrets.toml
        return os.getenv("GROQ_API_KEY", "")


def open_document(source: bytes | Path, name: str) -> None:
    try:
        with st.spinner("Reading and indexing the document..."):
            embed, rerank = models()
            index = retrieval.Retriever(load_pdf(source), embed, rerank)
    except ValueError as error:
        st.error(str(error))
    except Exception as error:  # a broken or encrypted PDF should not crash the app
        st.error(f"Could not process this PDF: {error}")
    else:
        st.session_state.update(index=index, doc_name=name, messages=[])


def readable(text: str) -> str:
    """Undo the PDF's hard line wrapping. For display only; the index keeps the raw text."""
    return " ".join(re.sub(r"(?<=\w)-\n(?=\w)", "", text).split())


def show_sources(sources: list[dict], cited: list[int], answered: bool) -> None:
    label = "Retrieved passages"
    if answered and cited:
        label = "Sources: " + ", ".join(f"S{n} (p. {sources[n - 1]['page']})" for n in cited)
    with st.expander(label, expanded=not answered):
        for number, source in enumerate(sources, start=1):
            mark = " · cited" if number in cited else ""
            st.markdown(f"**S{number} · page {source['page']}**{mark}")
            with st.container(height=130, border=True):
                st.text(readable(source["text"]))


with st.sidebar:
    st.header("Document")
    uploaded = st.file_uploader("Upload a PDF", type="pdf", help=f"Up to {MAX_MB} MB, with selectable text")
    if st.button("Process document", type="primary", width="stretch", disabled=uploaded is None):
        if uploaded.size > MAX_MB * 1024 * 1024:
            st.error(f"That file is larger than {MAX_MB} MB.")
        else:
            open_document(uploaded.getvalue(), uploaded.name)
    if st.button("Try the sample paper", width="stretch"):
        open_document(SAMPLE_PDF, SAMPLE_NAME)

    st.header("Answers")
    hosted_key = server_api_key()
    typed_key = st.text_input(
        "Groq API key (optional)",
        type="password",
        placeholder="Using the host's key" if hosted_key else "gsk_...",
        help="Free key at console.groq.com. Without one you still get passage search.",
    )
    api_key = typed_key or hosted_key
    model = st.selectbox("Model", generation.MODEL_CHOICES)

    st.header("Retrieval")
    mode = st.radio(
        "Search method",
        retrieval.MODES,
        index=retrieval.MODES.index("hybrid"),
        format_func={"dense": "Vector only", "bm25": "BM25 only", "hybrid": "Hybrid (BM25 + vector)"}.get,
    )
    use_reranker = st.toggle("Cross-encoder reranker", value=True)

st.title("📄 DocChat")
st.caption(
    "Ask questions about a PDF and check every answer against the page it came from. "
    f"Built by [Ansar Kamal]({LINKEDIN_URL}) · [Code and evaluation]({REPO_URL})"
)

if "index" not in st.session_state:
    st.info("Upload a PDF in the sidebar and press **Process document**, or press **Try the sample paper**.")
    st.markdown(
        "**Privacy:** the file is processed in memory by the machine running this app and is not saved by it. "
        "On the hosted demo, that machine is a Streamlit Cloud server. If you use a Groq key, your question "
        "and the retrieved passages are sent to Groq. Don't upload confidential files to a hosted demo."
    )
    st.stop()

index = st.session_state.index
st.markdown(f"**Active document:** {st.session_state.doc_name} · {len(index.chunks)} chunks")
if not api_key:
    st.warning("No Groq key: you'll see the best-matching passages, without a written answer.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"], message["cited"], message["answered"])

if question := st.chat_input("Ask a question about the document"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the document..."):
            hits = index.search(question, mode=mode, rerank=use_reranker)
        sources = [{"page": h.chunk.page, "text": h.chunk.text} for h in hits]
        cited, answered = [], False

        if not hits:
            content = "No passage matched that search. Try different words or another search method."
            st.markdown(content)
        elif not api_key:
            content = "Here are the passages that best match your question."
            st.markdown(content)
        else:
            box = st.empty()
            try:
                draft = ""
                for piece in generation.stream_answer(question, hits, api_key, model):
                    draft += piece
                    box.markdown(draft)
                content, cited = generation.check_citations(draft, len(hits))
                answered = bool(content)
                content = content or "The model returned an empty answer. Please try again."
            except Exception as error:
                content = f"The Groq request failed: {error}"
            box.markdown(content)
            if answered and not cited and generation.NOT_FOUND not in content:
                st.caption("⚠️ This answer has no citations, so check it against the passages below.")
        if sources:
            show_sources(sources, cited, answered)

    st.session_state.messages.append(
        {"role": "assistant", "content": content, "sources": sources, "cited": cited, "answered": answered}
    )
