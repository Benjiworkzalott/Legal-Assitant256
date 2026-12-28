This repo serves as training for companies.

embed 15s

## Phase 2 — retrieval over the Code de la consommation

The RAG pipeline parses current articles into dated chunks, embeds `embed_text` with
the configured Ollama embedding model (`bge-m3` by default), and caches vectors in
`data/processed/consommation_vectors.npz`. The cache is tied to both corpus content
and Ollama's model digest. Retrieval combines cosine similarity with BM25-style
lexical ranking using reciprocal-rank fusion, then filters by code and effective
date. Long articles can return multiple relevant chunks while citations remain
article-level.

Regenerate chunks from the processed articles:

```bash
uv run python -m legal_assistant256.RAG.chunk \
  --src data/processed/consommation.jsonl \
  --out data/processed/chunks.jsonl
```

Retrieve supporting articles (the first run calls the configured Ollama server to
embed the corpus and creates the local vector cache). The embedding model runs where
Ollama is installed; set `LEGAL_EMBEDDING_BASE_URL` when embeddings use a different
Ollama server than chat. Otherwise the app derives the Ollama API root from
`LEGAL_LLM_BASE_URL` (including its optional `/v1` suffix). Optionally set
`LEGAL_EMBEDDING_MODEL` (default `bge-m3`) and `LEGAL_EMBEDDING_API_KEY` if a separate
embedding endpoint requires authentication. Subsequent queries reuse cached vectors:

```bash
ollama pull bge-m3
uv run python -m legal_assistant256.RAG.demo \
  --question "Quel est le délai de rétractation après un achat à distance ?"
```

To generate a French response using the configured OpenAI-compatible provider, add
`--answer`. The answer prompt is versioned in `prompts/ask.md`; every legal claim is
structured with retrieved article IDs, and the application renders citations from
those IDs rather than accepting model-generated citations. If no retrieved result
meets the initial cosine threshold (0.35), the query abstains without calling the
LLM. The threshold is provisional and must be measured and tuned in phase 3.

This phase intentionally uses a local NumPy index to keep setup service-free. It is
not the final deployment store; pgvector and a reranker remain future work. The
current hybrid retrieval is a baseline, not a measured legal-quality guarantee.

## Phase 3 — evaluation

The retrieval gold set and runner are in [evaluation/](./evaluation/). It currently
contains 112 French questions over 28 current articles (four paraphrases per article);
the article IDs were checked against the processed corpus. Router accuracy uses the
separate labeled `prompts/router_test.jsonl` split. The runner reports Recall@k,
MRR@10, overall and per-intent router accuracy, and faithfulness/answer-relevance
scores from a small sample judged by the configured Ollama model.

```bash
uv run python -m evaluation.run --mode router
uv run python -m evaluation.run --mode bm25
uv run python -m evaluation.run --mode all
```

Runs append to `evaluation/runs.jsonl`. The quality judge is an approximate
same-model diagnostic, not independent validation; the gold questions also need
human review and broader coverage before their scores represent product quality.

On the 112-question, 28-article retrieval set, the Ollama `bge-m3` hybrid run
improved over BM25 at every cutoff: Recall@1 **0.321 → 0.438**, @3 **0.464 → 0.634**,
@5 **0.545 → 0.723**, @10 **0.643 → 0.821**, and MRR@10 **0.419 → 0.561**. At @10,
the correct article was retrieved for 92/112 hybrid queries versus 72/112 BM25
queries; the hybrid still misses 20 expected articles.

The previous local SentenceTransformers BGE-M3 run scored Recall@10 **0.830** and
MRR@10 **0.564**, slightly higher than the current Ollama run. The Ollama result
therefore establishes a measured baseline for the dependency-light setup, not
equivalence with the prior embedding implementation.

The router baseline (`gpt-oss:latest`, unchanged prompt) was **18/20 correct (90%)**
on two repeated runs. `analyze` was **2/4 (50%)**: a contract-dates question was
routed to `clarify`, and a question about an uploaded CDD was routed to `ask`.
The latest 10-answer Ollama quality sample scored **0.897 faithfulness /
0.900 relevance**; all ten answers were scored and none abstained. These are
same-model judge scores, not independent validation.

These are diagnostic baselines, not product-quality claims: the 112 queries are four
paraphrases of each of only 28 articles, and the ten-answer judge uses the same
`gpt-oss:latest` model as generation. The judge scores are not independent validation;
human review and broader query/article coverage are still needed. Full metrics and
per-query results are in [evaluation/runs.jsonl](./evaluation/runs.jsonl).