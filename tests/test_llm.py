import pytest

from fakes import FakeClient
from legal_assistant256.llm import complete_structured
from legal_assistant256.schemas import Intent, RouterOutput

GOOD = '{"intent": "ask", "confidence": 0.9, "reason": "question"}'


def run(client, **kw):
    return complete_structured(client, "m", "sys", "q", RouterOutput, **kw)


def test_valid_first_try():
    out, meta = run(FakeClient([GOOD]))
    assert out.intent == Intent.ask and meta["attempts"] == 1


def test_retries_after_bad_json_and_accumulates_meta():
    c = FakeClient(["not json", GOOD])
    out, meta = run(c)
    assert out.intent == Intent.ask
    assert meta["attempts"] == 2 and meta["tokens_in"] == 20
    assert "Invalid JSON" in c.calls[1]["messages"][-1]["content"]


def test_invalid_enum_and_out_of_range_confidence_are_rejected():
    bad = '{"intent": "Ask", "confidence": 1.7, "reason": "x"}'
    out, meta = run(FakeClient([bad, GOOD]))
    assert meta["attempts"] == 2


def test_raises_after_retries_exhausted():
    with pytest.raises(RuntimeError):
        run(FakeClient(["x", "x", "x"]), retries=2)


def test_missing_usage_does_not_crash():
    _, meta = run(FakeClient([GOOD], usage=False))
    assert meta["tokens_in"] == 0


def test_reasoning_effort_only_sent_when_set():
    c = FakeClient([GOOD, GOOD])
    run(c)
    run(c, reasoning_effort="low")
    assert "reasoning_effort" not in c.calls[0]
    assert c.calls[1]["reasoning_effort"] == "low"
