# Evaluation results

All-code run: `20270101T164738Z-all-codes`.

## Scope and method

The all-code gold set contains **1,132 synthetic questions** targeting **283 articles** across **72 codes**. It was generated from the DILA LEGI `2026-11-08` snapshot, selected as of `2027-01-01`, using `gpt-oss:latest` and prompt `gold-question-v1`. Up to four distinct articles were sampled per code and four question variants were generated per article.

The expected article IDs and code labels are checked against the processed corpus, but the generated question semantics have **not** been independently human-reviewed. Treat these numbers as diagnostic synthetic-benchmark results, not legal-quality claims. Metrics are article-level.

- Embedding model: `bge-m3`
- Dense similarity cutoff: `0.35`
- Gold dataset SHA-256: `9a8cb2cd15399c0e587d4fbcc39e7dfbb8fdd9837c806ded59149575e5550e3a`
- Run duration: 5321.0s
- Missing/stale vector-index build time included in run: 4864.6s

## End-to-end results

The end-to-end columns account for code-router mistakes: if top-1 routing chooses the wrong code, the expected source cannot be retrieved.

Code routing accuracy: **25.1%** (284/1132).

| Metric | BGE-M3 oracle code | BGE-M3 + router | BM25 oracle code | BM25 + router |
|---|---:|---:|---:|---:|
| Recall@1 | 0.644 | 0.166 | 0.715 | 0.171 |
| Recall@3 | 0.783 | 0.208 | 0.850 | 0.208 |
| Recall@5 | 0.830 | 0.222 | 0.879 | 0.216 |
| Recall@10 | 0.882 | 0.227 | 0.926 | 0.230 |
| MRR@10 | 0.723 | 0.188 | 0.788 | 0.191 |

Oracle-code columns force the known correct code and isolate retrieval quality. `+ router` columns zero out a query when top-1 routing selects the wrong code. BGE-M3 is the production dense retriever; BM25 is an evaluation baseline. These retrieval metrics do not evaluate answer generation.

## Per-code scores

| Code | Questions | Targets | Route accuracy | BGE R@10 | BGE + router R@10 | BM25 R@10 | BM25 + router R@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code civil | 16 | 4 | 0.0% | 1.000 | 0.000 | 1.000 | 0.000 |
| Code de commerce | 16 | 4 | 6.2% | 0.875 | 0.062 | 0.875 | 0.062 |
| Code de déontologie des architectes | 16 | 4 | 87.5% | 1.000 | 0.875 | 1.000 | 0.875 |
| Code de justice administrative | 16 | 4 | 62.5% | 0.938 | 0.562 | 0.875 | 0.562 |
| Code de justice militaire (nouveau) | 16 | 4 | 6.2% | 0.938 | 0.062 | 1.000 | 0.062 |
| Code de l'action sociale et des familles | 16 | 4 | 18.8% | 1.000 | 0.188 | 1.000 | 0.188 |
| Code de l'artisanat | 16 | 4 | 18.8% | 0.938 | 0.188 | 1.000 | 0.188 |
| Code de l'aviation civile | 16 | 4 | 0.0% | 1.000 | 0.000 | 1.000 | 0.000 |
| Code de l'entrée et du séjour des étrangers et du droit d'asile | 16 | 4 | 87.5% | 0.625 | 0.562 | 0.625 | 0.562 |
| Code de l'environnement | 16 | 4 | 6.2% | 0.625 | 0.062 | 0.750 | 0.062 |
| Code de l'expropriation pour cause d'utilité publique | 16 | 4 | 25.0% | 0.875 | 0.250 | 1.000 | 0.250 |
| Code de l'organisation judiciaire | 16 | 4 | 0.0% | 0.625 | 0.000 | 0.875 | 0.000 |
| Code de l'urbanisme | 16 | 4 | 31.2% | 0.875 | 0.250 | 1.000 | 0.312 |
| Code de l'éducation | 16 | 4 | 62.5% | 0.875 | 0.500 | 0.625 | 0.375 |
| Code de l'énergie | 16 | 4 | 31.2% | 0.875 | 0.250 | 0.938 | 0.312 |
| Code de la commande publique | 16 | 4 | 25.0% | 1.000 | 0.250 | 1.000 | 0.250 |
| Code de la consommation | 16 | 4 | 12.5% | 0.812 | 0.125 | 0.938 | 0.125 |
| Code de la construction et de l'habitation | 16 | 4 | 18.8% | 0.625 | 0.125 | 0.875 | 0.125 |
| Code de la défense | 16 | 4 | 0.0% | 0.938 | 0.000 | 1.000 | 0.000 |
| Code de la famille et de l'aide sociale | 16 | 4 | 6.2% | 1.000 | 0.062 | 1.000 | 0.062 |
| Code de la justice pénale des mineurs | 16 | 4 | 25.0% | 0.750 | 0.250 | 0.875 | 0.250 |
| Code de la mutualité | 16 | 4 | 18.8% | 0.875 | 0.188 | 0.875 | 0.125 |
| Code de la propriété intellectuelle | 16 | 4 | 0.0% | 0.625 | 0.000 | 1.000 | 0.000 |
| Code de la recherche | 16 | 4 | 18.8% | 1.000 | 0.188 | 1.000 | 0.188 |
| Code de la route | 16 | 4 | 37.5% | 0.812 | 0.312 | 0.625 | 0.312 |
| Code de la santé publique | 16 | 4 | 6.2% | 0.812 | 0.062 | 0.938 | 0.062 |
| Code de la sécurité intérieure | 16 | 4 | 6.2% | 0.812 | 0.062 | 0.875 | 0.062 |
| Code de la sécurité sociale | 16 | 4 | 0.0% | 0.688 | 0.000 | 0.750 | 0.000 |
| Code de la voirie routière | 16 | 4 | 18.8% | 0.875 | 0.188 | 1.000 | 0.188 |
| Code de procédure civile | 16 | 4 | 12.5% | 0.750 | 0.062 | 0.875 | 0.062 |
| Code de procédure pénale | 16 | 4 | 0.0% | 0.938 | 0.000 | 1.000 | 0.000 |
| Code des assurances | 16 | 4 | 18.8% | 0.750 | 0.062 | 1.000 | 0.188 |
| Code des communes | 16 | 4 | 31.2% | 1.000 | 0.312 | 1.000 | 0.312 |
| Code des communes de la Nouvelle-Calédonie | 16 | 4 | 18.8% | 0.812 | 0.188 | 0.938 | 0.125 |
| Code des douanes | 16 | 4 | 25.0% | 0.812 | 0.188 | 0.938 | 0.188 |
| Code des impositions sur les biens et services | 16 | 4 | 12.5% | 1.000 | 0.125 | 0.875 | 0.062 |
| Code des instruments monétaires et des médailles | 16 | 4 | 75.0% | 1.000 | 0.750 | 1.000 | 0.750 |
| Code des juridictions financières | 16 | 4 | 25.0% | 0.625 | 0.188 | 0.875 | 0.250 |
| Code des pensions civiles et militaires de retraite | 16 | 4 | 81.2% | 1.000 | 0.812 | 0.938 | 0.750 |
| Code des pensions de retraite des marins français du commerce, de pêche ou de plaisance | 16 | 4 | 12.5% | 1.000 | 0.125 | 0.938 | 0.125 |
| Code des ports maritimes | 16 | 4 | 37.5% | 1.000 | 0.375 | 1.000 | 0.375 |
| Code des postes et des communications électroniques | 16 | 4 | 18.8% | 0.938 | 0.125 | 1.000 | 0.188 |
| Code des procédures civiles d'exécution | 16 | 4 | 75.0% | 0.938 | 0.750 | 0.938 | 0.750 |
| Code des relations entre le public et l'administration | 16 | 4 | 43.8% | 0.875 | 0.438 | 0.875 | 0.438 |
| Code des transports | 16 | 4 | 18.8% | 1.000 | 0.188 | 1.000 | 0.188 |
| Code disciplinaire et pénal de la marine marchande | 4 | 1 | 0.0% | 1.000 | 0.000 | 1.000 | 0.000 |
| Code du cinéma et de l'image animée | 16 | 4 | 56.2% | 0.750 | 0.500 | 0.875 | 0.500 |
| Code du domaine de l'Etat | 16 | 4 | 6.2% | 0.938 | 0.062 | 0.875 | 0.062 |
| Code du domaine de l'Etat et des collectivités publiques applicable à la collectivité territoriale de Mayotte | 12 | 3 | 0.0% | 1.000 | 0.000 | 1.000 | 0.000 |
| Code du patrimoine | 16 | 4 | 25.0% | 1.000 | 0.250 | 1.000 | 0.250 |
| Code du service national | 16 | 4 | 18.8% | 0.750 | 0.125 | 1.000 | 0.188 |
| Code du sport | 16 | 4 | 12.5% | 0.938 | 0.125 | 0.938 | 0.125 |
| Code du tourisme | 16 | 4 | 50.0% | 0.875 | 0.438 | 1.000 | 0.500 |
| Code du travail | 16 | 4 | 25.0% | 0.625 | 0.250 | 0.625 | 0.250 |
| Code du travail maritime | 12 | 3 | 50.0% | 1.000 | 0.500 | 1.000 | 0.500 |
| Code forestier (nouveau) | 16 | 4 | 25.0% | 0.938 | 0.250 | 0.875 | 0.250 |
| Code général de la fonction publique | 16 | 4 | 37.5% | 1.000 | 0.375 | 1.000 | 0.375 |
| Code général de la propriété des personnes publiques | 16 | 4 | 12.5% | 0.688 | 0.125 | 1.000 | 0.125 |
| Code général des collectivités territoriales | 16 | 4 | 6.2% | 0.875 | 0.062 | 0.938 | 0.062 |
| Code général des impôts | 16 | 4 | 18.8% | 0.875 | 0.188 | 0.938 | 0.188 |
| Code général des impôts, annexe I | 16 | 4 | 31.2% | 1.000 | 0.312 | 1.000 | 0.312 |
| Code général des impôts, annexe II | 16 | 4 | 6.2% | 1.000 | 0.062 | 1.000 | 0.062 |
| Code général des impôts, annexe III | 16 | 4 | 0.0% | 0.938 | 0.000 | 0.812 | 0.000 |
| Code général des impôts, annexe IV | 16 | 4 | 12.5% | 0.875 | 0.125 | 0.875 | 0.125 |
| Code minier | 16 | 4 | 0.0% | 1.000 | 0.000 | 1.000 | 0.000 |
| Code minier (nouveau) | 16 | 4 | 50.0% | 0.875 | 0.500 | 0.875 | 0.500 |
| Code monétaire et financier | 16 | 4 | 31.2% | 1.000 | 0.312 | 1.000 | 0.312 |
| Code pénal | 16 | 4 | 62.5% | 0.625 | 0.250 | 0.688 | 0.312 |
| Code pénitentiaire | 16 | 4 | 12.5% | 1.000 | 0.125 | 1.000 | 0.125 |
| Code rural (ancien) | 16 | 4 | 18.8% | 1.000 | 0.188 | 1.000 | 0.188 |
| Code électoral | 16 | 4 | 62.5% | 1.000 | 0.625 | 0.938 | 0.625 |
| Livre des procédures fiscales | 16 | 4 | 12.5% | 0.938 | 0.125 | 1.000 | 0.125 |

## Answer quality spot check

The deterministic sample contained 10 questions: 10 scored and 0 abstained. Mean same-model faithfulness: 0.995; answer relevance: 0.995. This is a small, non-independent LLM-judge diagnostic, not human review.

## Consumer-code comparison

On the separate 112-question consumer-code set, the same-index benchmark reported BGE-M3 dense-only Recall@10 **0.920** / MRR@10 **0.644**, hybrid RRF **0.821 / 0.561**, and BM25-only **0.643 / 0.419**. This comparison is not a per-code all-corpus baseline.

## Artifacts and limitations

- Aggregate gold set: [`gold_all_codes.jsonl`](./gold_all_codes.jsonl)
- Per-code sets: [`gold_by_code/`](./gold_by_code/)
- Gold provenance and per-code question counts: [`gold_all_codes_manifest.json`](./gold_all_codes_manifest.json)
- Full metrics, per-question ranks, routing decisions, and index timings: [`runs.jsonl`](./runs.jsonl)
- Evaluation protocol: [`README.md`](./README.md)

The set samples only a few articles per code and consists of model-generated paraphrases. It does not cover every provision, multi-code questions, temporal questions, or independent human query formulations. Review and expand the set before using it as a product release gate.
