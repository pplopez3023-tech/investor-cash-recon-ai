"""PII masking. Runs FIRST, before matching, outputs or any AI prompt.

Names, emails and IBANs are replaced with stable tokens (a salted SHA-256 hash),
so the same investor gets the same token on every file and every month, but the
token cannot be turned back into a name without the secret salt.
"""
import hashlib
import os
import re

import pandas as pd

_DEMO_SALT = "demo-salt-change-me"


def _norm_name(x: str) -> str:
    x = str(x or "").upper()
    x = re.sub(r"[^A-Z ]", " ", x)
    x = re.sub(r"\bAL\b\s*", "AL", x)          # "AL MANSOORI" == "AL-MANSOORI"
    return re.sub(r"\s+", " ", x).strip()


class PIIMasker:
    def __init__(self, salt: str | None = None):
        self.salt = salt or os.environ.get("PII_SALT", _DEMO_SALT)

    def token(self, value, prefix="INV") -> str:
        v = _norm_name(value)
        if not v:
            return ""
        h = hashlib.sha256((self.salt + v).encode()).hexdigest()[:8].upper()
        return f"{prefix}-{h}"

    @staticmethod
    def mask_iban(iban) -> str:
        s = str(iban or "")
        return f"****{s[-4:]}" if len(s) >= 4 else ""

    def mask_ledger(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["investor_token"] = out["investor_name"].map(self.token)
        drop = [c for c in ["investor_name", "investor_email", "investor_iban"] if c in out]
        return out.drop(columns=drop)

    def mask_cash(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        names = out["counterparty_name"].fillna("")
        out["counterparty_token"] = names.map(self.token)
        # scrub the name out of the free-text description too
        desc = []
        for d, n, t in zip(out["description"].fillna(""), names, out["counterparty_token"]):
            desc.append(d.replace(n, t) if n and t else d)
        out["description"] = desc
        if "counterparty_iban" in out:
            out["counterparty_iban"] = out["counterparty_iban"].map(self.mask_iban)
        return out.drop(columns=["counterparty_name"])

    def mask_qb(self, df: pd.DataFrame) -> pd.DataFrame:
        # QuickBooks memos can carry the first part of a payer name: keep only system references
        out = df.copy()
        out["memo"] = out["memo"].fillna("").str.extract(r"((?:Bank feed )?STMT-\d{4}-\d{6}|Manual JE[^,]*)",
                                                          expand=False).fillna("")
        return out
