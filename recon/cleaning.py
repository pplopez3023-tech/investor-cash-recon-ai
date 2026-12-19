"""
DataCleaner: turns three messy system exports into clean, typed DataFrames.

The rules are written down in CLEANING_RULES.md first; this file implements them.
Principles:
  * Never guess money. A row with a blank or unreadable amount, date or currency
    that cannot be derived safely goes to QUARANTINE with a reason; it is not dropped silently.
  * Fix only what can be fixed with certainty (spacing, case, known synonyms, formats).
  * Log every rule: how many rows it touched, with a before/after example.
"""
from __future__ import annotations

import re
from datetime import datetime

import numpy as np
import pandas as pd
from rapidfuzz import process

TXN_TYPES = ["SUBSCRIPTION", "REDEMPTION", "DISTRIBUTION"]
TYPE_SYNONYMS = {"SUB": "SUBSCRIPTION", "REDEEM": "REDEMPTION", "DIST": "DISTRIBUTION"}
CCY_MAP = {"AED": "AED", "DHS": "AED", "DIRHAM": "AED", "USD": "USD", "US$": "USD", "USDC": "USDC", "USD COIN": "USDC"}
RAIL_MAP = {"BANK": "BANK", "BANK TRANSFER": "BANK", "CARD": "CARD", "CREDIT CARD": "CARD",
            "USDC": "USDC", "CRYPTO-USDC": "USDC"}
SOURCE_CCY = {"BANK-AED-OPS": "AED", "PSP-SETTLEMENT": "AED", "CUSTODY-USDC": "USDC"}

UNAMBIGUOUS_FORMATS = ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d", "%d-%b-%Y"]


class DataCleaner:
    def __init__(self, month: str):
        self.month = month               # "YYYY-MM": the period these files belong to
        self.log: list[dict] = []
        self.quarantine: list[pd.DataFrame] = []

    # ---------------------------------------------------------------- helpers
    def _note(self, file, rule, mask_or_n, before=None, after=None):
        n = int(mask_or_n.sum()) if hasattr(mask_or_n, "sum") else int(mask_or_n)
        self.log.append({"file": file, "rule": rule, "rows_affected": n,
                         "example_before": "" if before is None else str(before),
                         "example_after": "" if after is None else str(after)})

    def _quarantine(self, df, mask, file, reason):
        if mask.any():
            q = df[mask].copy()
            q.insert(0, "quarantine_reason", reason)
            q.insert(0, "file", file)
            self.quarantine.append(q.astype(str))
        self._note(file, f"QUARANTINE: {reason}", mask)
        return df[~mask].copy()

    @staticmethod
    def _strip_text(df):
        out = df.copy()
        for c in out.columns:
            if out[c].dtype == object or pd.api.types.is_string_dtype(out[c]):
                s = out[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
                out[c] = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA}).astype(object)
                out[c] = out[c].where(out[c].notna(), None)
        return out

    def parse_date(self, raw):
        """Return (Timestamp or None, rule used)."""
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            return None, "blank"
        s = str(raw).strip()
        for f in UNAMBIGUOUS_FORMATS:
            try:
                return pd.Timestamp(datetime.strptime(s, f)), "standard"
            except ValueError:
                pass
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", s):
            a, b, y = map(int, s.split("/"))
            day_first = month_first = None
            try:
                day_first = pd.Timestamp(year=y, month=b, day=a)      # UAE convention DD/MM/YYYY
            except ValueError:
                pass
            try:
                month_first = pd.Timestamp(year=y, month=a, day=b)    # US convention MM/DD/YYYY
            except ValueError:
                pass
            in_month = lambda d: d is not None and d.strftime("%Y-%m") == self.month  # noqa: E731
            if in_month(day_first):
                return day_first, "day-first (UAE)"
            if in_month(month_first):
                return month_first, "month-first corrected"
            return day_first or month_first, "day-first (UAE)"
        return None, "unreadable"

    @staticmethod
    def parse_amount(raw):
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            return np.nan
        if isinstance(raw, (int, float)):
            return float(raw)
        s = str(raw).strip().upper().replace("AED", "").replace(",", "").replace(" ", "")
        neg = s.startswith("(") and s.endswith(")")
        s = s.strip("()")
        try:
            v = float(s)
        except ValueError:
            return np.nan
        return -abs(v) if neg else v

    def _dates(self, df, col, file):
        parsed = [self.parse_date(v) for v in df[col]]
        rules = pd.Series([r for _, r in parsed], index=df.index)
        new = pd.Series([d for d, _ in parsed], index=df.index, dtype="datetime64[ns]")
        nonstd = rules.isin(["day-first (UAE)", "month-first corrected"]) | df[col].astype(str).str.contains(
            r"[A-Za-z]|:|/", regex=True, na=False)
        ex = df.loc[nonstd, col].head(1)
        self._note(file, f"{col}: mixed formats converted to one date type", nonstd,
                   ex.iloc[0] if len(ex) else None, new[ex.index[0]].date() if len(ex) else None)
        mf = rules.eq("month-first corrected")
        ex = df.loc[mf, col].head(1)
        self._note(file, f"{col}: US-format date (MM/DD) detected and corrected", mf,
                   ex.iloc[0] if len(ex) else None, new[ex.index[0]].date() if len(ex) else None)
        df = df.copy()
        df[col] = new
        df = self._quarantine(df, rules.isin(["blank", "unreadable"]), file, f"{col} blank or unreadable")
        return df

    def _amounts(self, df, col, file):
        before = df[col].copy()
        new = before.map(self.parse_amount)
        plain = before.astype(str).str.fullmatch(r"-?\d+(\.\d+)?")
        changed = before.notna() & ~plain
        ex = before[changed].head(1)
        self._note(file, f"{col}: text amounts ('AED 1,250.00', '(1,250.00)') converted to numbers", changed,
                   ex.iloc[0] if len(ex) else None, new[ex.index[0]] if len(ex) else None)
        df = df.copy()
        df[col] = new.astype(float)
        return self._quarantine(df, df[col].isna(), file, f"{col} blank or unreadable")

    def _map_values(self, df, col, mapping, file, allowed=None, fuzzy=False):
        raw = df[col]
        up = raw.astype("string").str.upper().str.strip()
        new = up.map(lambda v: mapping.get(v, v) if pd.notna(v) else None)
        if fuzzy and allowed:
            def fz(v):
                if v is None or v in allowed:
                    return v
                m = process.extractOne(v, allowed, score_cutoff=70)
                return m[0] if m else v
            new = new.map(fz)
        changed = raw.notna() & (raw.astype(str) != new.astype(str))
        ex = raw[changed].head(1)
        self._note(file, f"{col}: case, spacing, synonyms and typos standardized", changed,
                   ex.iloc[0] if len(ex) else None, new[ex.index[0]] if len(ex) else None)
        df = df.copy()
        df[col] = new
        return df

    def _exact_duplicates(self, df, file, key):
        dup = df.duplicated(keep="first")
        self._note(file, "exact repeated rows (double export) removed", dup)
        df = df[~dup].copy()
        conflict = df.duplicated(subset=[key], keep="first")
        return self._quarantine(df, conflict, file, f"same {key} with different values")

    # ---------------------------------------------------------------- per file
    def clean_ledger(self, L):
        f = "platform_ledger.csv"
        L = self._strip_text(L)
        L = self._exact_duplicates(L, f, "txn_id")
        L = self._dates(L, "txn_date", f)
        L = self._amounts(L, "amount", f)
        neg = L["amount"] < 0
        self._note(f, "amount: negative sign removed (direction comes from txn_type)", neg)
        L["amount"] = L["amount"].abs()
        L = self._map_values(L, "txn_type", TYPE_SYNONYMS, f, allowed=TXN_TYPES, fuzzy=True)
        L = self._quarantine(L, ~L["txn_type"].isin(TXN_TYPES), f, "txn_type not recognised")
        L = self._map_values(L, "payment_rail", RAIL_MAP, f)
        L = self._quarantine(L, ~L["payment_rail"].isin(["BANK", "CARD", "USDC"]), f, "payment_rail not recognised")
        L = self._map_values(L, "currency", CCY_MAP, f)
        infer = L["currency"].isna() & L["payment_rail"].eq("USDC")
        self._note(f, "currency blank on USDC rail: set to USDC (the rail fixes the currency)", infer)
        L.loc[infer, "currency"] = "USDC"
        L = self._quarantine(L, ~L["currency"].isin(["AED", "USD", "USDC"]), f,
                             "currency blank on bank/card rail: cannot convert to AED safely")
        refs = L["reference"].astype("string")
        fixed = refs.str.upper().str.replace(" ", "", regex=False)
        ch = (refs.notna() & (refs != fixed)).fillna(False)
        ex = refs[ch].head(1)
        self._note(f, "reference: upper-cased and spaces removed", ch,
                   ex.iloc[0] if len(ex) else None, fixed[ex.index[0]] if len(ex) else None)
        L["reference"] = fixed.astype(object).where(fixed.notna(), None)
        self._note(f, "reference blank: kept; matching falls back to investor + amount", L["reference"].isna())
        L["reference"] = L["reference"].fillna("NO-REF")
        L["investor_name"] = L["investor_name"].fillna("")
        self._note(f, "clean rows out", len(L))
        return L.reset_index(drop=True)

    def clean_cash(self, C):
        f = "cash_statements.csv"
        C = self._strip_text(C)
        C = self._exact_duplicates(C, f, "stmt_id")
        C = self._dates(C, "value_date", f)
        C = self._amounts(C, "amount", f)
        desc = C["description"].astype("string")
        up = desc.str.upper()
        ch = desc.notna() & (desc != up)
        self._note(f, "description: upper-cased so references can be read", ch)
        C["description"] = up.fillna("").astype(object)
        C = self._map_values(C, "currency", CCY_MAP, f)
        expected = C["source"].map(SOURCE_CCY)
        fix = C["currency"].isna() | (C["currency"] != expected)
        self._note(f, "currency blank/inconsistent: set from account (each account has one currency)", fix)
        C["currency"] = expected
        C = self._quarantine(C, C["currency"].isna(), f, "unknown cash source")
        C["counterparty_name"] = C["counterparty_name"].fillna("").astype(str).str.upper()
        if "counterparty_iban" in C:
            C["counterparty_iban"] = C["counterparty_iban"].fillna("")
        self._note(f, "clean rows out", len(C))
        return C.reset_index(drop=True)

    def clean_qb(self, Q):
        f = "quickbooks_gl.csv"
        Q = self._strip_text(Q)
        Q = self._exact_duplicates(Q, f, "qb_txn_id")
        Q = self._dates(Q, "txn_date", f)
        Q = self._amounts(Q, "amount_aed", f)
        Q["memo"] = Q["memo"].fillna("")
        self._note(f, "clean rows out", len(Q))
        return Q.reset_index(drop=True)

    def report(self):
        log = pd.DataFrame(self.log)
        q = pd.concat(self.quarantine, ignore_index=True) if self.quarantine else pd.DataFrame(
            columns=["file", "quarantine_reason"])
        return log, q
