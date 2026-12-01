"""Read-only access to the systems of record (stand-ins for ERP tables).

In production these would be API calls to S/4HANA, Shopify, an accounting system,
etc. The agent only ever gets READ tools; nothing here can post or pay."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load(name: str):
    return json.loads((DATA_DIR / name).read_text())


def normalize(text: str) -> str:
    """Lowercase and strip everything but letters/digits: 'INV-A 1990' == 'inva1990'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


_SUFFIXES = re.compile(r"\b(pte|ltd|limited|inc|llc|co|sdn|bhd)\b\.?", re.I)


def _vendor_key(name: str) -> str:
    return normalize(_SUFFIXES.sub("", name))


class Store:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.vendors = json.loads((data_dir / "vendors.json").read_text())
        self.pos = {p["po_number"]: p for p in json.loads((data_dir / "purchase_orders.json").read_text())}
        self.grs = {g["po_number"]: g for g in json.loads((data_dir / "goods_receipts.json").read_text())}
        self.history = json.loads((data_dir / "invoice_history.json").read_text())

    # --- tools -------------------------------------------------------------
    def find_vendor(self, name: str) -> Optional[dict]:
        key = _vendor_key(name)
        for v in self.vendors:
            if key in {_vendor_key(n) for n in [v["name"], *v["aliases"]]}:
                return v
        return None

    def get_purchase_order(self, po_number: str) -> Optional[dict]:
        wanted = normalize(po_number)
        return next((p for p in self.pos.values() if normalize(p["po_number"]) == wanted), None)

    def find_open_purchase_orders(self, vendor_name: str) -> list[dict]:
        v = self.find_vendor(vendor_name)
        return [p for p in self.pos.values() if v and p["vendor_id"] == v["vendor_id"]]

    def get_goods_receipt(self, po_number: str) -> Optional[dict]:
        return self.grs.get(po_number)

    def is_duplicate(self, vendor_id: str, invoice_number: str) -> bool:
        n = normalize(invoice_number)
        return any(h["vendor_id"] == vendor_id and normalize(h["invoice_number"]) == n for h in self.history)


@lru_cache(maxsize=1)
def default_store() -> Store:
    return Store()
