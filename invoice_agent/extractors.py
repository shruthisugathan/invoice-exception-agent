"""Turn raw invoice text into a validated ExtractedInvoice.

Two implementations share one interface:
  * LLMExtractor  - Claude with tool calling + schema-validated structured output
  * RuleExtractor - regex parser for the known template; no network, used in CI

The extractor's only job is reading. It never decides whether to pay."""
from __future__ import annotations

import json
import os
import re
from typing import Protocol

from pydantic import ValidationError

from .data import Store
from .models import ExtractedInvoice, InvoiceLine


class ExtractionError(Exception):
    pass


class Extractor(Protocol):
    name: str

    def extract(self, text: str) -> ExtractedInvoice: ...


# --------------------------------------------------------------------------- rule-based
class RuleExtractor:
    name = "rules"

    _field = {
        "vendor_name": r"^Vendor:\s*(.+)$",
        "invoice_number": r"^Invoice No:\s*(.+)$",
        "invoice_date": r"^Invoice Date:\s*(.+)$",
        "po_number": r"^PO Ref:\s*(.+)$",
        "currency": r"^Currency:\s*([A-Za-z]{3})\s*$",
        "stated_total": r"^Total:\s*([\d,]+\.?\d*)\s*$",
    }
    _line = re.compile(r"^-\s*(?:(?P<sku>[A-Z0-9-]+)\s+)?(?P<desc>.+?)\s*\|\s*qty\s*(?P<qty>[\d.]+)\s*\|\s*unit\s*(?P<price>[\d,.]+)\s*$", re.M)

    def extract(self, text: str) -> ExtractedInvoice:
        out: dict = {}
        for key, pat in self._field.items():
            m = re.search(pat, text, re.M | re.I)
            out[key] = m.group(1).strip() if m else None
        if out["po_number"] and out["po_number"].lower() in {"none", "n/a", "-"}:
            out["po_number"] = None
        if out["stated_total"]:
            out["stated_total"] = float(out["stated_total"].replace(",", ""))
        out["lines"] = [
            InvoiceLine(sku=m["sku"], description=m["desc"], quantity=float(m["qty"]),
                        unit_price=float(m["price"].replace(",", "")))
            for m in self._line.finditer(text)
        ]
        try:
            return ExtractedInvoice(**out)
        except ValidationError as e:
            raise ExtractionError(f"rule extraction failed schema: {e.error_count()} errors") from e


# --------------------------------------------------------------------------- LLM
SYSTEM = """You extract supplier invoices into structured data for an accounts-payable system.
Rules:
- Copy values exactly as printed. Never correct, round or "fix" numbers.
- If the PO number is not printed, you MAY call find_open_purchase_orders to suggest one,
  but then set po_number_inferred=true. Never present a guessed PO as printed.
- Use sku only if an item code is printed on the line.
- When done, call submit_extraction exactly once. Do not reply in plain text."""


def _inline_refs(schema: dict) -> dict:
    """Pydantic emits $defs/$ref; inline them so the tool schema is self-contained."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].split("/")[-1]]))
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


class LLMExtractor:
    name = "llm"
    MAX_TURNS = 6          # hard stop on tool loops
    MAX_SCHEMA_RETRIES = 2 # model gets the validation error back and may fix it

    def __init__(self, store: Store, model: str | None = None, client=None):
        import anthropic  # imported lazily so the offline path has no dependency

        self.store = store
        self.model = model or os.getenv("INVOICE_AGENT_MODEL", "claude-sonnet-5-5")
        self.client = client or anthropic.Anthropic()
        self.tools = [
            {
                "name": "find_open_purchase_orders",
                "description": "Read-only. List purchase orders for a vendor name. Use only when no PO number is printed.",
                "input_schema": {"type": "object", "properties": {"vendor_name": {"type": "string"}},
                                 "required": ["vendor_name"]},
            },
            {
                "name": "submit_extraction",
                "description": "Submit the final structured invoice.",
                "input_schema": _inline_refs(ExtractedInvoice.model_json_schema()),
            },
        ]

    def _run_tool(self, name: str, args: dict) -> str:
        if name == "find_open_purchase_orders":
            pos = self.store.find_open_purchase_orders(args.get("vendor_name", ""))
            return json.dumps([{"po_number": p["po_number"], "currency": p["currency"],
                                "skus": [l["sku"] for l in p["lines"]]} for p in pos])
        return json.dumps({"error": f"unknown tool {name}"})

    def extract(self, text: str) -> ExtractedInvoice:
        messages = [{"role": "user", "content": f"<invoice>\n{text}\n</invoice>"}]
        schema_failures = 0
        for _ in range(self.MAX_TURNS):
            resp = self.client.messages.create(model=self.model, max_tokens=2000, system=SYSTEM,
                                               tools=self.tools, messages=messages)
            messages.append({"role": "assistant", "content": resp.content})
            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                raise ExtractionError("model stopped without calling submit_extraction")
            results = []
            for tu in tool_uses:
                if tu.name == "submit_extraction":
                    try:
                        return ExtractedInvoice(**tu.input)
                    except ValidationError as e:
                        schema_failures += 1
                        if schema_failures > self.MAX_SCHEMA_RETRIES:
                            raise ExtractionError(f"schema invalid after retries: {e}") from e
                        results.append({"type": "tool_result", "tool_use_id": tu.id, "is_error": True,
                                        "content": f"Validation failed, fix and resubmit: {e}"})
                else:
                    results.append({"type": "tool_result", "tool_use_id": tu.id,
                                    "content": self._run_tool(tu.name, tu.input)})
            messages.append({"role": "user", "content": results})
        raise ExtractionError(f"no valid extraction within {self.MAX_TURNS} turns")
