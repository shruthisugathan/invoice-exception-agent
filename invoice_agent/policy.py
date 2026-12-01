"""Deterministic 3-way match. No model is involved in any decision made here.

Why: approving money is a rule with an audit requirement. A model can misread a
number; this code cannot, and every outcome is explainable by a reason code."""
from __future__ import annotations

from dataclasses import dataclass

from .data import Store
from .models import Decision, ExtractedInvoice, Finding

SEVERITY_ORDER = [Decision.REJECT, Decision.NEEDS_REVIEW, Decision.NEEDS_APPROVAL, Decision.AUTO_APPROVE]


@dataclass(frozen=True)
class Policy:
    price_tolerance_pct: float = 2.0       # unit price may drift this much vs PO
    total_tolerance_abs: float = 0.01      # rounding allowance for header vs lines
    approval_threshold: float = 10_000.0   # above this, a human always signs off


def evaluate(inv: ExtractedInvoice, store: Store, policy: Policy = Policy()) -> tuple[Decision, list[Finding], dict]:
    f: list[Finding] = []
    ctx: dict = {"vendor_id": None, "po_number": inv.po_number}

    def add(code: str, sev: Decision, detail: str):
        f.append(Finding(code=code, severity=sev, detail=detail))

    # 1. Extraction self-consistency: catches misread digits before anything else.
    if abs(inv.lines_total - inv.stated_total) > policy.total_tolerance_abs:
        add("TOTAL_MISMATCH", Decision.NEEDS_REVIEW,
            f"Line items sum to {inv.lines_total:.2f} but invoice states {inv.stated_total:.2f}")

    # 2. Vendor
    vendor = store.find_vendor(inv.vendor_name)
    if not vendor:
        add("UNKNOWN_VENDOR", Decision.NEEDS_REVIEW, f"No vendor master record for '{inv.vendor_name}'")
        return decide(f), f, ctx
    ctx["vendor_id"] = vendor["vendor_id"]
    if vendor["status"] != "active":
        add("VENDOR_BLOCKED", Decision.REJECT, f"Vendor {vendor['vendor_id']} is {vendor['status']}")

    # 3. Duplicate (normalized, so 'INV-A 1990' matches 'INV-A-1990')
    if store.is_duplicate(vendor["vendor_id"], inv.invoice_number):
        add("DUPLICATE_INVOICE", Decision.REJECT, f"{inv.invoice_number} already recorded for {vendor['vendor_id']}")

    # 4. Purchase order
    if not inv.po_number:
        add("MISSING_PO", Decision.NEEDS_REVIEW, "No PO number on the invoice")
        return decide(f), f, ctx
    if inv.po_number_inferred:
        add("PO_INFERRED", Decision.NEEDS_REVIEW,
            f"PO {inv.po_number} was suggested by lookup, not printed on the invoice; confirm before posting")
    po = store.get_purchase_order(inv.po_number)
    if not po:
        add("PO_NOT_FOUND", Decision.NEEDS_REVIEW, f"PO {inv.po_number} does not exist")
        return decide(f), f, ctx
    ctx["po_number"] = po["po_number"]
    if po["vendor_id"] != vendor["vendor_id"]:
        add("PO_VENDOR_MISMATCH", Decision.NEEDS_REVIEW,
            f"PO {po['po_number']} belongs to {po['vendor_id']}, invoice is from {vendor['vendor_id']}")
    if po["currency"] != inv.currency:
        add("CURRENCY_MISMATCH", Decision.NEEDS_REVIEW, f"Invoice in {inv.currency}, PO in {po['currency']}")

    # 5. Line-level match against PO and goods receipt
    po_lines = {l["sku"]: l for l in po["lines"]}
    gr = store.get_goods_receipt(po["po_number"]) or {"lines": []}
    received = {l["sku"]: l["received_quantity"] for l in gr["lines"]}
    for line in inv.lines:
        pl = po_lines.get(line.sku or "")
        if not pl:
            add("LINE_NOT_ON_PO", Decision.NEEDS_REVIEW, f"'{line.sku or line.description}' is not on {po['po_number']}")
            continue
        # Rounded: raw float math makes exactly +2.0% evaluate as 2.0000000000000018% and
        # wrongly flag a price that sits on the tolerance boundary (caught by test_tolerance_boundary).
        variance = round((line.unit_price - pl["unit_price"]) / pl["unit_price"] * 100, 6) if pl["unit_price"] else 0.0
        if abs(variance) > policy.price_tolerance_pct:
            add("PRICE_VARIANCE", Decision.NEEDS_REVIEW,
                f"{line.sku}: billed {line.unit_price:.2f} vs PO {pl['unit_price']:.2f} ({variance:+.1f}%)")
        got = received.get(line.sku, 0)
        if line.quantity > got:
            add("QTY_EXCEEDS_RECEIPT", Decision.NEEDS_REVIEW,
                f"{line.sku}: billed {line.quantity:g}, only {got:g} received")

    # 6. Approval threshold applies even to perfect matches
    if inv.stated_total > policy.approval_threshold:
        add("ABOVE_APPROVAL_THRESHOLD", Decision.NEEDS_APPROVAL,
            f"Total {inv.stated_total:,.2f} exceeds auto-approval limit {policy.approval_threshold:,.2f}")

    return decide(f), f, ctx


def decide(findings: list[Finding]) -> Decision:
    for sev in SEVERITY_ORDER:
        if any(x.severity == sev for x in findings):
            return sev
    return Decision.AUTO_APPROVE
