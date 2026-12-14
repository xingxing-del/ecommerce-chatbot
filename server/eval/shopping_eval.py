"""Offline AI PM Evaluation Runner for Chinese E-Commerce Shopping Agent.

Evaluates:
1. Intent routing accuracy
2. Budget extraction accuracy
3. Primary tool selection hit-rate
4. Price & out-of-stock hallucination detection accuracy
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

SERVICES_DIR = Path(__file__).resolve().parents[1] / "services"
if str(SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICES_DIR))

from cn_shopping_guide import detect_shopping_intent, verify_grounded_response


def run_eval(dataset_path: Path = Path(__file__).with_name("dataset_cn_ecommerce.json")) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    total = len(cases)
    intent_hits = 0
    tool_hits = 0
    budget_total = 0
    budget_hits = 0
    guardrail_hits = 0
    failures: List[Dict[str, Any]] = []

    for case in cases:
        decision = detect_shopping_intent(case["query"])
        audit = verify_grounded_response(case["sample_reply"], case["catalog"])

        intent_ok = decision.intent == case["expected_intent"]
        tool_ok = case["expected_tool"] in decision.recommended_tools
        guardrail_ok = audit.grounded == case["expect_grounded"]

        if intent_ok:
            intent_hits += 1
        if tool_ok:
            tool_hits += 1
        if guardrail_ok:
            guardrail_hits += 1

        budget_ok = True
        if case["expected_max_price"] is not None:
            budget_total += 1
            budget_ok = decision.max_price == float(case["expected_max_price"])
            if budget_ok:
                budget_hits += 1

        if not (intent_ok and tool_ok and guardrail_ok and budget_ok):
            failures.append(
                {
                    "id": case["id"],
                    "intent_ok": intent_ok,
                    "got_intent": decision.intent,
                    "tool_ok": tool_ok,
                    "budget_ok": budget_ok,
                    "got_max_price": decision.max_price,
                    "guardrail_ok": guardrail_ok,
                    "audit": audit.to_dict(),
                }
            )

    return {
        "total_cases": total,
        "intent_accuracy": round(intent_hits / total, 4),
        "tool_hit_rate": round(tool_hits / total, 4),
        "budget_extraction_accuracy": round(budget_hits / max(1, budget_total), 4),
        "hallucination_guardrail_accuracy": round(guardrail_hits / total, 4),
        "failures": failures,
    }


if __name__ == "__main__":
    summary = run_eval()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(0 if not summary["failures"] else 1)
