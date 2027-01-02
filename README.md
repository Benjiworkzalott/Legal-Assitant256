# French Legal Assistant

A portfolio project for source-grounded French legal information retrieval and
generation. The assistant is informational only; it does not provide legal advice.

## Project status

The current vertical slice implements **ASK** over the DILA LEGI open-data snapshot:
an embedding-based code router selects one code, BGE-M3 retrieves article chunks from
that code, and a configured OpenAI-compatible chat model returns only claims
supported by retrieved articles. Article-level citations are rendered from source
IDs, not invented by the model. If retrieval finds no sufficiently similar source,
or the model cannot support an answer from the excerpts, the assistant abstains.

**DRAFT and ANALYZE are not implemented yet.** The current browser interface is a
local Streamlit prototype; there is no public demo or production deployment.

## Architecture

```mermaid
flowchart LR
    Q[Question] --> R[BGE-M3 code-profile router]
    R -->|top-1 code| I[Per-code article chunk index]
    I --> D[BGE-M3 cosine retrieval]
    D -->|no source above threshold| N[Fixed no-source response]
    D -->|retrieved excerpts| L[Configured chat model]
    L -->|claims with retrieved source IDs| A[Answer with article citations]
    L -->|insufficient evidence| F[Fixed insufficient-source response]
```

- **Corpus:** current articles from 72 codes with records in the DILA snapshot dated
  2026-11-08. This is a reproducible snapshot, not a live Légifrance feed.
- **Code routing:** BGE-M3 compares the question to profiles formed from official
  code titles and common section names. An exact official title in the query takes
  precedence over semantic top-1 routing.
- **Retrieval:** only the selected code's shard and vector cache are loaded. Results
  are ranked by BGE-M3 cosine similarity, filtered by effective date and a
  provisional minimum similarity of 0.35. BM25 is retained only as an evaluation
  baseline; it does not rank application results.
- **Safety:** source excerpts are treated as untrusted data. The answer prompt
  requires source IDs for every claim; citations are rendered by the application.
  Uploaded-document analysis, emergency flows, and authentication are not
  implemented.
- **Runtime:** Python 3.12+, `uv`-locked dependencies, Streamlit, NumPy, and
  Ollama-compatible embedding/chat endpoints configurable in `.env`.

## Quick start

Requirements: Python 3.12+, `uv`, and reachable embedding and chat endpoints. The
example configuration uses Ollama with `bge-m3` for embeddings.

```bash
uv sync --locked
test -f .env || cp .env.example .env
ollama pull bge-m3
```

Set `LEGAL_LLM_BASE_URL`, `LEGAL_LLM_MODEL`, and optionally the separate
`LEGAL_EMBEDDING_*` settings in `.env`. `.env` is ignored by Git; do not commit
credentials or expose an unauthenticated Ollama server to the public internet.

If the processed files are not present, download the DILA archive (large download;
see [Data_Sources.md](./Data_Sources.md)) and build the in-force corpus:

```bash
mkdir -p data/raw/legi
curl --fail --location \
  https://echanges.dila.gouv.fr/OPENDATA/LEGI/Freemium_legi_global_20261108-140000.tar.gz \
  --output data/raw/legi.tar.gz
tar -xzf data/raw/legi.tar.gz -C data/raw/legi
uv run python -m legal_assistant256.RAG.build \
  --src data/raw/legi --as-of 2026-11-08
uv run python -m legal_assistant256.RAG.chunk
```

Build or reuse a selected code's embedding index, then launch the local app:

```bash
uv run python -m legal_assistant256.RAG.retrieve --code "Code de la consommation"
uv run streamlit run src/legal_assistant256/RAG/streamlit_app.py
```

The first request for a code builds its vector cache; later requests reuse it.
`uv run python -m legal_assistant256.RAG.retrieve --all` intentionally builds every
code's cache and may take a long time. The CLI can also search or answer one question:

```bash
uv run python -m legal_assistant256.RAG.demo \
  --question "Quel est le délai de rétractation après un achat à distance ?" \
  --answer
```

## Evaluation

Phase 3 creates code-specific retrieval gold sets from DILA article sources, checks
their source IDs against the corpus, evaluates code routing and dense retrieval per
code, and reports aggregate/per-code Recall@k and MRR@10. The sets are
LLM-generated synthetic questions, not human-adjudicated legal benchmarks.

- Completed all-code run: 1,132 questions across 72 codes. With the correct code
  supplied, BGE-M3 dense retrieval reached Recall@10 **0.882** (MRR@10 **0.723**);
  the BM25 baseline scored **0.926 / 0.788**. Top-1 semantic code routing was only
  **25.1%** accurate, reducing route-aware Recall@10 to **0.227** for BGE-M3.
  These diagnostic synthetic-set results show that routing, and potentially the
  current dense-only choice, need improvement before broad quality claims.
- [Evaluation results and limitations](./evaluation/RESULTS.md)
- [Gold-set generation and evaluation commands](./evaluation/README.md)
- [Existing consumer-code gold set](./evaluation/gold_retrieval.jsonl)

Run unit tests and static checks:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Reproducible project setup and data pipeline | Complete |
| 1 | Ollama, typed settings, embeddings, structured outputs | Complete |
| 2 | In-force multi-code corpus, per-code BGE-M3 RAG, source-grounded ASK prototype | Complete |
| 3 | Gold sets, routing/retrieval evaluation, measured baselines and result report | Complete |
| 4 | Improve routing/retrieval against Phase 3 baselines; then add LangGraph and validate ASK, DRAFT, ANALYZE, clarify and out-of-scope paths | Planned |
| 5 | FastAPI, streaming, request limits, polished Streamlit client | Planned |
| 6 | Multi-stage Docker, Azure Container Apps deployment, scale-to-zero and cost controls | Planned |
| 7 | Terraform/Bicep and GitHub Actions for test, evaluation, build and deployment | Planned |
| 8 | Tracing, cost-per-query metrics, security/privacy review and portfolio polish | Planned |

## Known limitations

- The DILA corpus is a dated snapshot; it can lag legal changes.
- Top-1 semantic code routing must be assessed on broad, human-reviewed queries.
- The gold set covers sampled articles, not every provision. Synthetic paraphrases
  can contain ambiguity even when their expected article IDs are mechanically
  verified; human review is required before making quality claims.
- The 0.35 similarity threshold is provisional. Retrieval quality, answer quality,
  and latency must be monitored as the dataset and models change.
- No production authentication, hosted deployment, or cost guarantee is in place.
