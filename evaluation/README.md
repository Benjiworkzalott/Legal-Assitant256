# Phase 3 evaluation

The headline, per-code results and limitations are published in
[RESULTS.md](./RESULTS.md).

`gold_retrieval.jsonl` contains 112 French questions anchored to 28 current
Code de la consommation articles. Each target has four paraphrases; article IDs and
numbers were checked against the processed DILA LEGI corpus, sourced under Licence
Ouverte v2.0 (see [Data_Sources.md](../Data_Sources.md)). This is a
bootstrap, source-grounded set, not an independently authored or human-adjudicated
benchmark. Expand it with external and human-reviewed questions before treating the
scores as product-quality evidence.

The runner reports article-level Recall@1/3/5/10 and MRR@10 for a full-corpus BM25
baseline and for BGE-M3 dense-only retrieval using the configured Ollama embedding
model. It also reports router accuracy overall and per intent from
`prompts/router_test.jsonl`. A deterministic sample of at most ten distinct gold
articles is answered and judged by the configured Ollama model for faithfulness and
answer relevance on a 0–1 scale. This is a lightweight LLM-judge approximation, not
Ragas; generation and judge use the same model by default, so scores are diagnostics
rather than independent truth.

Run just the labeled router set:

```bash
uv run python -m evaluation.run --mode router
```

Run the lexical retrieval baseline without building embeddings:

```bash
uv run python -m evaluation.run --mode bm25
```

Run BM25 and Ollama-backed dense-only retrieval (the first retrieval run embeds the
corpus and caches vectors; later runs reuse the cache):

```bash
uv run python -m evaluation.run --mode all
```

The runner reads the embedding endpoint, key, model, and timeout from the separate
`LEGAL_EMBEDDING_*` settings in `.env`. When the embedding URL is unset it reuses the
chat endpoint URL, but it never reuses the chat API key. Override the embedding model
or endpoint with `--embedding-model` and `--embedding-base-url`. Use
`--quality-sample-size 0` to omit generated answers and the LLM judge. Each run is appended to
`evaluation/runs.jsonl` with dataset hashes, prompt hash, Ollama model digest,
configuration, and metrics. Keep every baseline row; compare changes using the same
datasets, model, and settings before tuning prompts, retrieval, or the abstention
threshold.

## All-code benchmark

Generate up to four stratified article targets for each indexed code and four
synthetic query variants per target. The generator sends only selected DILA article
excerpts to the configured chat model, validates that every returned target ID is
one of the supplied articles, and writes resumable per-code sets under
`gold_by_code/` plus the aggregate `gold_all_codes.jsonl`:

```bash
uv run python -m evaluation.generate_all_codes_gold
```

The generated set is a bootstrap benchmark: article IDs and numbers are checked
against the source corpus, but question meaning is not independently human-validated.
Review the synthetic questions before treating scores as product-quality evidence.
Use `--force` to regenerate the per-code sets.

Evaluate semantic code routing, BGE-M3 dense retrieval and BM25 baseline per code,
end-to-end retrieval after routing, and a deterministic sample of ten answer-quality
judgments:

```bash
uv run python -m evaluation.evaluate_all_codes
```

The evaluator reuses valid per-code vector caches and builds missing ones. With 154k
chunks, first-time embedding every code can take substantial time and requires access
to the configured Ollama endpoint. To skip answer generation and LLM judging, pass
`--quality-sample-size 0`. Run results append to `runs.jsonl`; summaries belong in
`RESULTS.md`.

The 2026-12-29 remote BGE-M3 per-code smoke tests are also recorded in `runs.jsonl`.
General top-1 routing selected the Code de la consommation for 85/112 consumer-code
questions (75.9%). After adding exact official-title precedence, title-only checks
selected the expected profile for 72/72 codes; this does not establish semantic
routing quality. A Code civil query explicitly naming article 1240 routed to that
code and retrieved article 1240 at rank 1. Its per-code index took 85.16 seconds to
build (2,899 chunks).

A same-index three-way comparison on those 112 questions found BGE-M3 dense-only
best: Recall@10 **0.920** / MRR@10 **0.644**, versus hybrid RRF **0.821 / 0.561**
and BM25-only **0.643 / 0.419**. Dense-only used the same cosine similarity cutoff
(0.35); the result suggests BM25 fusion currently hurts this dataset. It is not
evidence that dense-only will win across all codes or broader query types.
The first consumer-code vector index took 69.3 seconds to build, and a warm
retrieval query took 0.19 seconds (retrieval only, no answer generation). These
results do not evaluate retrieval quality for the other codes. The general-query
gold set is consumer-code-only, and one expected consumer article ranked 12th in the
hybrid run.

A warm-index Code civil CLI answer using the configured chat model took 36.01 seconds
including CLI startup and cited article 1240. This is one end-to-end CLI sample, not a
Streamlit browser-submit latency benchmark; it is recorded separately in `runs.jsonl`.
