from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class InvoiceLine(BaseModel):
    sku: Optional[str] = Field(None, description="Item code exactly as printed, if present")
    description: str
    quantity: float = Field(gt=0)
    unit_price: float = Field(ge=0)

    @property
    def amount(self) -> float:
        return round(self.quantity * self.unit_price, 2)


class ExtractedInvoice(BaseModel):
    """Structured output the extractor must produce. Anything that fails this
    schema never reaches the matching logic."""

    vendor_name: str
    invoice_number: str
    invoice_date: Optional[str] = None
    po_number: Optional[str] = Field(None, description="PO number exactly as printed; null if absent")
    po_number_inferred: bool = Field(
        False, description="True if the PO number was NOT printed and was guessed via lookup"
    )
    currency: str = Field(min_length=3, max_length=3)
    lines: list[InvoiceLine] = Field(min_length=1)
    stated_total: float = Field(ge=0)

    @field_validator("currency")
    @classmethod
    def upper_currency(cls, v: str) -> str:
        return v.upper()

    @property
    def lines_total(self) -> float:
        return round(sum(l.amount for l in self.lines), 2)


class Decision(str, Enum):
    AUTO_APPROVE = "AUTO_APPROVE"      # safe to post without a human
    NEEDS_APPROVAL = "NEEDS_APPROVAL"  # clean match, but policy requires a human sign-off
    NEEDS_REVIEW = "NEEDS_REVIEW"      # exception: a human must investigate
    REJECT = "REJECT"                  # must not be paid (duplicate, blocked vendor)


class Finding(BaseModel):
    code: str
    severity: Decision
    detail: str


class Result(BaseModel):
    invoice_number: Optional[str]
    vendor_id: Optional[str]
    po_number: Optional[str]
    decision: Decision
    findings: list[Finding]
    extractor: str
    summary: str = ""
