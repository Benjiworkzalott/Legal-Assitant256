import json
from pathlib import Path

from legal_assistant256.schemas import Intent

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    lines = (ROOT / "prompts" / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_every_intent_is_described_in_prompt():
    prompt = (ROOT / "prompts" / "router.md").read_text(encoding="utf-8")
    missing = [i.value for i in Intent if i.value not in prompt]
    assert not missing, f"intents missing from prompt: {missing}"


def test_gold_labels_are_valid_intents():
    valid = {i.value for i in Intent}
    for f in ("router_gold.jsonl", "router_test.jsonl"):
        assert all(r["intent"] in valid for r in load(f)), f


def test_no_duplicates_or_dev_test_leakage():
    dev = [r["query"] for r in load("router_gold.jsonl")]
    test = [r["query"] for r in load("router_test.jsonl")]
    assert len(dev) == len(set(dev))
    assert not set(dev) & set(test), "held-out set overlaps the dev set"
