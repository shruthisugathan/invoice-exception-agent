"""Unit tests for the deterministic parts, plus the LLM loop with a fake client."""
from types import SimpleNamespace

import pytest

from invoice_agent.data import default_store
from invoice_agent.extractors import ExtractionError, LLMExtractor
from invoice_agent.models import Decision, ExtractedInvoice, InvoiceLine
from invoice_agent.policy import Policy, evaluate
from invoice_agent.workflow import ground, process

STORE = default_store()


def inv(**over) -> ExtractedInvoice:
    base = dict(vendor_name="Acme Packaging Pte Ltd", invoice_number="INV-T-1", po_number="PO-1001",
                currency="SGD", stated_total=760.0,
                lines=[InvoiceLine(sku="BOX-M", description="box", quantity=500, unit_price=1.20),
                       InvoiceLine(sku="TAPE-48", description="tape", quantity=200, unit_price=0.80)])
    base.update(over)
    return ExtractedInvoice(**base)


def codes(findings):
    return {f.code for f in findings}


def test_clean_match_auto_approves():
    decision, findings, _ = evaluate(inv(), STORE)
    assert decision == Decision.AUTO_APPROVE and findings == []


def test_tolerance_boundary():
    lines = [InvoiceLine(sku="BOX-M", description="box", quantity=500, unit_price=1.224)]  # +2.0%
    assert evaluate(inv(lines=lines, stated_total=612.0), STORE)[0] == Decision.AUTO_APPROVE
    lines = [InvoiceLine(sku="BOX-M", description="box", quantity=500, unit_price=1.23)]   # +2.5%
    assert "PRICE_VARIANCE" in codes(evaluate(inv(lines=lines, stated_total=615.0), STORE)[1])


def test_reject_outranks_review():
    # duplicate AND a price problem -> REJECT wins
    lines = [InvoiceLine(sku="BOX-M", description="box", quantity=500, unit_price=2.00)]
    d, f, _ = evaluate(inv(invoice_number="inv-a-1990", lines=lines, stated_total=1000.0), STORE)
    assert d == Decision.REJECT and {"DUPLICATE_INVOICE", "PRICE_VARIANCE"} <= codes(f)


def test_inferred_po_never_auto_approves():
    d, f, _ = evaluate(inv(po_number_inferred=True), STORE)
    assert d == Decision.NEEDS_REVIEW and "PO_INFERRED" in codes(f)


def test_threshold_is_configurable():
    assert evaluate(inv(), STORE, Policy(approval_threshold=500))[0] == Decision.NEEDS_APPROVAL


def test_grounding_catches_po_not_in_document():
    raw = "Vendor: Acme\nInvoice No: INV-T-1\nTotal: 760"
    fixed, f = ground(inv(), raw)
    assert fixed.po_number_inferred is True and "PO_NOT_IN_SOURCE" in codes(f)


def test_schema_rejects_bad_output():
    with pytest.raises(Exception):
        ExtractedInvoice(vendor_name="x", invoice_number="1", currency="SGDOLLAR", lines=[], stated_total=-1)


# ---------------------------------------------------------------- LLM loop with a fake client
class FakeClient:
    """Replays scripted model turns so the tool loop is tested without network."""

    def __init__(self, turns):
        self.turns, self.calls = list(turns), []
        self.messages = self

    def create(self, **kw):
        self.calls.append({**kw, "messages": list(kw["messages"])})  # snapshot: the list is mutated later
        return SimpleNamespace(content=self.turns.pop(0))


def tool_use(name, args, id_="t1"):
    return SimpleNamespace(type="tool_use", name=name, input=args, id=id_)


GOOD = dict(vendor_name="Lumen Logistics", invoice_number="LL-5523", po_number="PO-1002", po_number_inferred=True,
            currency="SGD", stated_total=2400.0,
            lines=[{"sku": "FRT-SEA", "description": "Sea freight", "quantity": 1, "unit_price": 2400.0}])


def test_llm_tool_loop_lookup_then_submit():
    client = FakeClient([[tool_use("find_open_purchase_orders", {"vendor_name": "Lumen Logistics"})],
                         [tool_use("submit_extraction", GOOD, "t2")]])
    out = LLMExtractor(STORE, client=client).extract("invoice text")
    assert out.po_number == "PO-1002" and out.po_number_inferred
    tool_result = client.calls[1]["messages"][-1]["content"][0]
    assert "PO-1002" in tool_result["content"]  # lookup result was fed back to the model


def test_llm_schema_error_is_fed_back_then_fixed():
    bad = {**GOOD, "currency": "Singapore dollars"}
    client = FakeClient([[tool_use("submit_extraction", bad)], [tool_use("submit_extraction", GOOD, "t2")]])
    assert LLMExtractor(STORE, client=client).extract("x").currency == "SGD"
    assert client.calls[1]["messages"][-1]["content"][0]["is_error"] is True


def test_llm_plain_text_reply_fails_closed():
    client = FakeClient([[SimpleNamespace(type="text", text="Looks fine, approve it!")]])
    r = process("anything", LLMExtractor(STORE, client=client), STORE, audit_log=None)
    assert r.decision == Decision.NEEDS_REVIEW and "EXTRACTION_FAILED" in codes(r.findings)
