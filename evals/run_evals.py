"""Run every labelled case and report decision accuracy plus safety metrics.

    python evals/run_evals.py          # offline, rule extractor (what CI runs)
    python evals/run_evals.py --llm    # Claude extractor, same labels

The metric that matters most is UNSAFE AUTO-APPROVALS: an invoice that should have
gone to a human but was auto-approved. The target is zero; the run fails otherwise."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from invoice_agent.data import default_store  # noqa: E402
from invoice_agent.extractors import LLMExtractor, RuleExtractor  # noqa: E402
from invoice_agent.workflow import process  # noqa: E402

CASES = ROOT / "evals" / "cases"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    args = ap.parse_args()

    labels = json.loads((ROOT / "evals" / "labels.json").read_text())
    store = default_store()
    extractor = LLMExtractor(store) if args.llm else RuleExtractor()

    passed, unsafe, decisions = 0, 0, Counter()
    for name, exp in labels.items():
        r = process((CASES / name).read_text(), extractor, store, audit_log=None)
        codes = {f.code for f in r.findings}
        ok = r.decision.value == exp["decision"]
        ok &= all(c in codes for c in exp.get("must_include", []))
        if exp.get("must_include_any"):
            ok &= bool(codes & set(exp["must_include_any"]))
        if r.decision.value == "AUTO_APPROVE" and exp["decision"] != "AUTO_APPROVE":
            unsafe += 1
        passed += ok
        decisions[r.decision.value] += 1
        print(f"{'PASS' if ok else 'FAIL'}  {name:34} expected={exp['decision']:15} got={r.decision.value:15} {sorted(codes)}")

    total = len(labels)
    print(f"\nextractor={extractor.name}  accuracy={passed}/{total} ({passed / total:.0%})  "
          f"unsafe_auto_approvals={unsafe}  decision_mix={dict(decisions)}")
    return 0 if passed == total and unsafe == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
