"""Orchestration: extract -> ground -> evaluate -> log. One entry point: process()."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .data import Store, normalize
from .extractors import ExtractionError, Extractor
from .models import Decision, ExtractedInvoice, Finding, Result
from .policy import Policy, decide, evaluate

AUDIT_LOG = Path("audit_log.jsonl")


def ground(inv: ExtractedInvoice, raw_text: str) -> tuple[ExtractedInvoice, list[Finding]]:
    """Verify extractor claims against the source text, regardless of which extractor ran.

    Guardrail: a model may 'helpfully' fill in a PO it found via lookup and report it as
    printed. If the PO string is not in the document, it is forced to inferred=True,
    which policy will never auto-approve."""
    findings: list[Finding] = []
    src = normalize(raw_text)
    if inv.po_number and not inv.po_number_inferred and normalize(inv.po_number) not in src:
        inv = inv.model_copy(update={"po_number_inferred": True})
        findings.append(Finding(code="PO_NOT_IN_SOURCE", severity=Decision.NEEDS_REVIEW,
                                detail=f"Extractor reported PO {inv.po_number} as printed, but it is not in the document"))
    if normalize(inv.invoice_number) not in src:
        findings.append(Finding(code="INVOICE_NO_NOT_IN_SOURCE", severity=Decision.NEEDS_REVIEW,
                                detail=f"Invoice number {inv.invoice_number} not found in the document"))
    return inv, findings


def process(raw_text: str, extractor: Extractor, store: Store, policy: Policy = Policy(),
            audit_log: Path | None = AUDIT_LOG) -> Result:
    t0 = time.perf_counter()
    try:
        inv = extractor.extract(raw_text)
    except ExtractionError as e:
        # Fail closed: anything we cannot read goes to a human, never to auto-approve.
        result = Result(invoice_number=None, vendor_id=None, po_number=None, decision=Decision.NEEDS_REVIEW,
                        findings=[Finding(code="EXTRACTION_FAILED", severity=Decision.NEEDS_REVIEW, detail=str(e))],
                        extractor=extractor.name)
    else:
        inv, grounding = ground(inv, raw_text)
        _, findings, ctx = evaluate(inv, store, policy)
        findings = grounding + findings
        result = Result(invoice_number=inv.invoice_number, vendor_id=ctx["vendor_id"], po_number=ctx["po_number"],
                        decision=decide(findings), findings=findings, extractor=extractor.name)
    result.summary = summarize(result)
    if audit_log:
        _log(result, time.perf_counter() - t0, audit_log)
    return result


def summarize(r: Result) -> str:
    """Reviewer-facing note. Deterministic on purpose: it is built only from findings,
    so it cannot state anything the checks did not establish."""
    head = f"{r.invoice_number or 'Unreadable invoice'} -> {r.decision.value}"
    if not r.findings:
        return head + ": matched PO and goods receipt within tolerance."
    return head + ": " + "; ".join(f"[{f.code}] {f.detail}" for f in r.findings)


def _log(r: Result, seconds: float, path: Path) -> None:
    rec = {"ts": datetime.now(timezone.utc).isoformat(), "latency_s": round(seconds, 3), **r.model_dump(mode="json")}
    with path.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
