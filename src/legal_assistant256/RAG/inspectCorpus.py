import json
import statistics as st
from collections import Counter
from pathlib import Path

CORPUS_PATH = Path("data/processed/consommation.jsonl")


def main() -> None:
    rows = [json.loads(line) for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines()]
    lengths = [len(row["text"]) for row in rows]
    quantiles = st.quantiles(lengths, n=20)
    print("articles:", len(rows), "| by prefix:", Counter(row["num"][0] for row in rows))
    print(
        "empty text:",
        sum(length == 0 for length in lengths),
        "| <50 chars:",
        sum(0 < length < 50 for length in lengths),
    )
    print(f"chars median={st.median(lengths):.0f} p95={quantiles[18]:.0f} max={max(lengths)}")
    numbers = {row["num"] for row in rows}
    for number in ("L221-18", "L217-3", "L212-1"):
        print(number, "present" if number in numbers else "MISSING")

    for row in rows:
        if row["num"].startswith("l") or len(row["text"]) < 50 or len(row["text"]) > 15000:
            preview = row["text"][:300].replace("\n", " / ")
            print(row["num"], len(row["text"]), "|", preview, "\n")


if __name__ == "__main__":
    main()
