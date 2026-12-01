"""Usage:
    python -m invoice_agent.cli evals/cases/01_clean_match.txt            # offline rule extractor
    python -m invoice_agent.cli evals/cases/09_missing_po.txt --llm       # Claude (needs ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import default_store
from .extractors import LLMExtractor, RuleExtractor
from .workflow import process


def main() -> None:
    ap = argparse.ArgumentParser(description="Process one invoice through the 3-way match workflow")
    ap.add_argument("invoice", type=Path)
    ap.add_argument("--llm", action="store_true", help="use the Claude extractor instead of rules")
    args = ap.parse_args()

    store = default_store()
    extractor = LLMExtractor(store) if args.llm else RuleExtractor()
    result = process(args.invoice.read_text(), extractor, store)
    print(result.summary)
    print(json.dumps(result.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
