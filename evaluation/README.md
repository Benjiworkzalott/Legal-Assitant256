# Phase 3 evaluation

`gold_retrieval.jsonl` contains 112 French questions anchored to 28 current
Code de la consommation articles. Each target has four paraphrases; article IDs and
numbers were checked against the processed DILA LEGI corpus, sourced under Licence
Ouverte v2.0 (see [Data_Sources.md](../Data_Sources.md)). This is a
bootstrap, source-grounded set, not an independently authored or human-adjudicated
benchmark. Expand it with external and human-reviewed questions before treating the
scores as product-quality evidence.

The runner reports article-level Recall@1/3/5/10 and MRR@10 for a full-corpus BM25
baseline, and for the hybrid system using the configured Ollama embedding model. It
also reports router accuracy overall and per intent from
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

Run the Ollama-backed hybrid baseline (the first run embeds the corpus and caches
vectors; later runs reuse the cache):

```bash
uv run python -m evaluation.run --mode all
```

The runner uses `LEGAL_EMBEDDING_BASE_URL` when set; otherwise it derives the Ollama
API root from `LEGAL_LLM_BASE_URL`. Override the embedding model or endpoint with
`--embedding-model` and `--embedding-base-url`. Use `--quality-sample-size 0` to omit
generated answers and the LLM judge. Each run is appended to
`evaluation/runs.jsonl` with dataset hashes, prompt hash, Ollama model digest,
configuration, and metrics. Keep every baseline row; compare changes using the same
datasets, model, and settings before tuning prompts, retrieval, or the abstention
threshold.
