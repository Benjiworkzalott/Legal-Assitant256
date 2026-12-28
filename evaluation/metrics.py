from collections import Counter
from collections.abc import Sequence

INTENTS = ("ask", "draft", "analyze", "clarify", "out_of_scope")


def retrieval_metrics(
    expected: Sequence[set[str]],
    retrieved: Sequence[Sequence[str]],
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float | int]:
    if not expected or len(expected) != len(retrieved):
        raise ValueError("Expected and retrieved results must have equal non-zero lengths")
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError("k_values must contain positive integers")
    if any(not article_ids for article_ids in expected):
        raise ValueError("Each question must have at least one expected article")

    metrics: dict[str, float | int] = {"num_queries": len(expected)}
    for k in sorted(set(k_values)):
        recalls = [
            len(expected_ids.intersection(returned[:k])) / len(expected_ids)
            for expected_ids, returned in zip(expected, retrieved, strict=True)
        ]
        metrics[f"recall@{k}"] = sum(recalls) / len(recalls)

    reciprocal_ranks = []
    max_k = max(k_values)
    for expected_ids, returned in zip(expected, retrieved, strict=True):
        rank = next(
            (
                position
                for position, article_id in enumerate(returned[:max_k], start=1)
                if article_id in expected_ids
            ),
            None,
        )
        reciprocal_ranks.append(0.0 if rank is None else 1 / rank)
    metrics[f"mrr@{max_k}"] = sum(reciprocal_ranks) / len(reciprocal_ranks)
    return metrics


def router_metrics(expected: Sequence[str], predicted: Sequence[str]) -> dict[str, object]:
    if not expected or len(expected) != len(predicted):
        raise ValueError("Expected and predicted intents must have equal non-zero lengths")

    correct_by_intent = Counter()
    support_by_intent = Counter(expected)
    confusion: dict[str, dict[str, int]] = {
        intent: {label: 0 for label in INTENTS} for intent in INTENTS
    }
    for actual, guess in zip(expected, predicted, strict=True):
        if actual not in confusion:
            raise ValueError(f"Unknown expected intent: {actual}")
        if guess not in INTENTS:
            raise ValueError(f"Unknown predicted intent: {guess}")
        confusion[actual][guess] += 1
        if actual == guess:
            correct_by_intent[actual] += 1

    per_intent = {
        intent: {
            "support": support_by_intent[intent],
            "accuracy": correct_by_intent[intent] / support_by_intent[intent]
            if support_by_intent[intent]
            else None,
        }
        for intent in INTENTS
    }
    return {
        "num_examples": len(expected),
        "accuracy": sum(a == p for a, p in zip(expected, predicted, strict=True)) / len(expected),
        "per_intent": per_intent,
        "confusion_matrix": confusion,
    }
