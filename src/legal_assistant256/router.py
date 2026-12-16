# scripts/run_router_gold.py
import json
import statistics
import time
from pathlib import Path

from legal_assistant256.llm import complete_structured, make_client
from legal_assistant256.schemas import RouterOutput
from legal_assistant256.settings import get_settings

ROOT = Path(__file__).resolve().parents[2]
s = get_settings()
client = make_client(s)
system = (ROOT / "prompts" / "router.md").read_text(encoding="utf-8")

# Load the router test data in a readable, line‑by‑line format.
content = (ROOT / "prompts" / "router_test.jsonl").read_text(encoding="utf-8")
rows = [json.loads(line) for line in content.splitlines() if line.strip()]

# Warm‑up the model to avoid latency spikes during measurement.
complete_structured(
    client,
    s.llm_model,
    system,
    "Bonjour",
    RouterOutput,
    reasoning_effort=s.llm_reasoning_effort,
)

valid, correct, lat, toks, errors = 0, 0, [], [], []
for r in rows:
    try:
        out, m = complete_structured(
            client,
            s.llm_model,
            system,
            r["query"],
            RouterOutput,
            reasoning_effort=s.llm_reasoning_effort,
        )
    except RuntimeError:
        continue
    valid += 1
    lat.append(m["latency_s"])
    toks.append(m["tokens_out"])
    if out.intent.value == r["intent"]:
        correct += 1
    else:
        errors.append((r["intent"], out.intent.value, r["query"]))
    time.sleep(4)  # avoid rate limit

print(
    f"valid {valid}/{len(rows)} | acc {correct}/{valid} | "
    f"median latency {statistics.median(lat):.1f}s | median out_tok {statistics.median(toks):.0f}"
)
for exp, got, q in errors:
    print(f"  expected={exp:12} got={got:12} | {q}")
