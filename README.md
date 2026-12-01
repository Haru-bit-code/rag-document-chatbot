# 📄 DocChat: RAG with hybrid search, reranking, citations and an evaluation

Ask questions about a PDF and check every answer against the page it came from.

![tests](https://github.com/Haru-bit-code/rag-document-chatbot/actions/workflows/tests.yml/badge.svg)

**[🚀 Live demo](https://rag-document-chatbot-bwcju5lannbmbapddhvfmb.streamlit.app/)** (press *Try the sample paper*; a free app may take a minute to wake) · Built by [Ansar Kamal](https://www.linkedin.com/in/ansar-kamal-268045330/)

![DocChat loading the sample paper and returning cited passages](assets/docchat_demo.gif)

<sub>Recorded without an API key, so it shows retrieval only. With a free Groq key, DocChat also writes an answer that cites these passages.</sub>

## Result

On 45 questions about an 8-page physics paper, upgrading retrieval raised **hit rate@4 from 57.8% to 91.1%** and **hit rate@1 from 33.3% to 73.3%**.

| Retrieval | Hit@1 | Hit@4 | MRR@10 | Median latency |
|---|---|---|---|---|
| Vector only (original) | 33.3% | 57.8% | 0.475 | 4 ms |
| BM25 only | 64.4% | 88.9% | 0.761 | <1 ms |
| Hybrid (BM25 + vector) | 51.1% | 77.8% | 0.630 | 4 ms |
| Vector + reranker | 66.7% | 86.7% | 0.736 | 91 ms |
| **Hybrid + reranker (default)** | **73.3%** | **91.1%** | **0.796** | 89 ms |

Latency is for retrieval only, measured on the author's Mac, and will differ on other hardware.

Comparing the original with the new default, question by question: at top 4, **15 questions were fixed and none broke** (exact McNemar test, p < 0.001). At top 1, 20 were fixed and 2 got worse. [`eval/results.json`](eval/results.json) has every question's rank under every system.

### What the numbers say

- **The original baseline was weak partly because of silent truncation.** `all-MiniLM-L6-v2` reads at most 256 tokens. With 1,000-character chunks, 35 of the 49 chunks here are longer than that, so 18.6% of all tokens were never embedded (the reference pages are included in these counts; among pages 1–5, 16 of 28 chunks are over the limit). BM25 reads the whole chunk, and the reranker accepts up to 512 tokens.
- **Hybrid search alone did not beat BM25 here.** Rank fusion gives both retrievers equal weight, so the weaker vector ranking pulled BM25's results down. With the reranker on top, hybrid finished first, but its lead over BM25 alone at top 4 is only one question (91.1% vs 88.9%). That is too small to call a real difference on 45 questions.
- **The reranker costs latency** (about 90 ms against under 10 ms), which is small next to an LLM call.

### How it was measured

Each question in [`eval/questions.jsonl`](eval/questions.jsonl) has one or more short quotes copied from the paper. A retrieved chunk counts as a hit if it contains one of them. No LLM judges anything, so you can reproduce the quality numbers without an API key:

```bash
python -m eval.run_eval
```

All systems search the same chunks (1,000 characters, 200 overlap), and the first row uses the original app's retrieval method (MiniLM vectors, FAISS, top 4). Retrieval settings (20 candidates, RRF constant 60, top 4) were fixed before the first run and not tuned afterwards.

### Limits of this evaluation

- It covers **one document**, and the questions were drafted by an AI assistant that had read it. Shared wording between question and paper can favour BM25. Don't expect the same numbers on other documents.
- A quote-based label can miss another passage that also answers the question. This can undercount hits for any system.
- It measures **retrieval, not answer quality**. Faithfulness of the generated answers has not been measured.
- 45 questions is small: one question is worth 2.2 points.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
        PDF[PDF upload] --> P[pypdf<br/>text per page] --> C[Chunks<br/>1000 chars, 200 overlap<br/>+ page number]
        C --> E[MiniLM embeddings] --> F[(FAISS<br/>cosine)]
        C --> T[Tokenizer] --> B[(BM25)]
    end
    subgraph Answering
        Q[Question] --> F & B
        F -- top 20 --> R[Reciprocal<br/>Rank Fusion]
        B -- top 20 --> R
        R -- top 20 --> X[Cross-encoder<br/>reranker]
        X -- top 4, labelled S1 to S4 --> L[LLM on Groq<br/>gpt-oss-120b]
        L --> V[Citation check] --> A[Answer + page sources]
    end
```

| Step | Choice | Why |
|---|---|---|
| Keyword search | BM25 (`rank-bm25`) | Finds exact terms such as grant numbers, symbols and names |
| Vector search | `all-MiniLM-L6-v2` + FAISS | Small, runs on CPU, matches by meaning |
| Fusion | Reciprocal Rank Fusion | Combines ranks, so the two score scales never need calibrating |
| Reranker | `ms-marco-MiniLM-L-6-v2` | Reads question and passage together; small enough for CPU |
| LLM | `openai/gpt-oss-120b` on Groq (or `gpt-oss-20b`) | Hosted, fast, with a free tier |
| UI | Streamlit | The search method and reranker can be switched live |

### Citations

Retrieved passages are labelled `S1`–`S4` and the model must cite them after each factual sentence. The app removes any citation to a passage that doesn't exist, lists the cited page numbers, shows the passage text, and warns when an answer has no citations. This checks that a citation **points to a real passage**, not that the passage proves the sentence, so read the source when it matters.

## Run it

Python 3.12 recommended.

```bash
git clone https://github.com/Haru-bit-code/rag-document-chatbot
```

```bash
cd rag-document-chatbot && python -m venv .venv && source .venv/bin/activate && pip install -r requirements-dev.txt
```

```bash
streamlit run app.py
```

The first document downloads the two models from Hugging Face. Passage search works with no key. For written answers, paste a free key from [console.groq.com](https://console.groq.com) into the sidebar.

If you host the app, you can set `GROQ_API_KEY` as an environment variable or Streamlit secret so visitors don't need a key. Their questions then count against **your** quota.

```bash
pytest -q
```

The tests use stand-in embedding, reranking and LLM functions, so they are fast and need no model download or key. GitHub Actions runs them on pull requests and pushes to `main`.

## Project structure

```
app.py                 Streamlit UI
docchat/loader.py      PDF text extraction and page-aware chunking
docchat/retrieval.py   BM25, FAISS, rank fusion, reranking
docchat/generation.py  Prompt, streaming and citation check
eval/                  Questions, metrics, runner and saved results
tests/                 Retrieval, citation, eval and UI tests
data/                  Sample paper
```

## Privacy and limitations

- Files are processed in memory and not saved by the app. Each browser session has its own index. On the live demo, processing happens on a Streamlit Cloud server. With a Groq key, the question and retrieved passages are sent to Groq. Don't upload confidential files to a hosted demo.
- Scanned PDFs need OCR first. Equations, tables and figures often extract badly.
- Each question is answered on its own, so follow-ups such as "explain that" don't work yet.
- Next experiment: size chunks by tokens to fit the embedding model's limit, and test it on a **new** set of questions across several documents.

## Sample document

M. Fairbairn, M. O. Olea-Romacho, J. Urrutia and V. Vaskonen, *JWST Constraints on Primordial Magnetic Fields*, [arXiv:2604.24835v1](https://arxiv.org/abs/2604.24835v1), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Included unmodified.
