"""
ReconPipeline: a reusable, month-agnostic reconciliation pipeline.

    platform ledger  <->  cash statements (bank, card PSP, USDC custody)  <->  QuickBooks

Stages (each is its own method, so each can be tested and swapped):
    1. load + clean        -> fix dates, blanks and text errors (DataCleaner), quarantine the rest
       validate            -> data-quality checks on the cleaned files
    2. mask                -> PII replaced by tokens before anything else happens
    3. standardize         -> one currency (AED), signed amounts, references extracted
    4. match (leg 1)       -> ledger vs cash, in four passes from strict to loose
    5. features            -> describe every exception in numbers the model can read
    6. classify            -> ExceptionClassifier (XGBoost) predicts type, confidence, risk
    7. match (leg 2)       -> cash vs QuickBooks
    8. summarize           -> KPIs and tie-outs that must reconcile to zero

Next month: drop three CSVs into data/raw/<YYYY-MM>/ and call run("<YYYY-MM>").
The previous month's ledger is picked up automatically so late settlements clear.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

REF_TOKEN_RE = __import__("re").compile(r"RWA-(?:SUB|RED|DST)-\d{4}-\d{1,6}")


def ref_similarity(ref: str, description: str) -> float:
    """100 = exact reference, 75 = one typo, 50 = truncated/two edits, 0 = no reference."""
    if not ref or ref == "NO-REF" or not description:
        return 0.0
    best = 99
    for tok in REF_TOKEN_RE.findall(description):
        best = min(best, Levenshtein.distance(ref, tok))
    return float(max(0, 100 - 25 * best))

from .cleaning import DataCleaner
from .config import REQUIRED_COLUMNS, ReconConfig
from .masking import PIIMasker

RAIL_TO_SOURCE = {"BANK": "BANK-AED-OPS", "CARD": "PSP-SETTLEMENT", "USDC": "CUSTODY-USDC"}
REF_RE = r"(RWA-(?:SUB|RED|DST)-\d{4}-\d{6})"
FEATURES = [
    "amount_aed_log", "has_candidate", "ref_similarity", "token_match", "diff_pct", "abs_diff_aed",
    "diff_is_round", "date_gap_days", "days_to_month_end", "candidate_already_matched",
    "same_inv_amount_count", "same_ref_count", "is_usd", "is_usdc", "rail_bank", "rail_card",
    "type_subscription", "type_redemption", "type_distribution",
]


@dataclass
class ReconResult:
    month: str
    config: dict
    validation: list
    ledger: pd.DataFrame
    cash: pd.DataFrame
    exceptions: pd.DataFrame
    qb: pd.DataFrame
    tieout_cash: pd.DataFrame
    tieout_qb: pd.DataFrame
    kpis: dict
    cleaning_log: pd.DataFrame = None
    quarantine: pd.DataFrame = None
    timings: dict = field(default_factory=dict)


def discover_months(raw_dir="data/raw"):
    raw = Path(raw_dir)
    need = set(REQUIRED_COLUMNS)
    return sorted(p.name for p in raw.iterdir()
                  if p.is_dir() and need.issubset({f.name for f in p.iterdir()}))


def prev_month(month: str) -> str:
    y, m = map(int, month.split("-"))
    y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return f"{y:04d}-{m:02d}"


class ReconPipeline:
    def __init__(self, config: ReconConfig | None = None, classifier=None, masker: PIIMasker | None = None):
        self.cfg = config or ReconConfig()
        self.classifier = classifier
        self.masker = masker or PIIMasker()

    # ------------------------------------------------------------------ 1. load + validate
    def load_month(self, month: str, raw_dir="data/raw"):
        d = Path(raw_dir) / month
        frames = {f: pd.read_csv(d / f) for f in REQUIRED_COLUMNS}
        p = Path(raw_dir) / prev_month(month) / "platform_ledger.csv"
        prior = pd.read_csv(p) if p.exists() else None
        return frames["platform_ledger.csv"], frames["cash_statements.csv"], frames["quickbooks_gl.csv"], prior

    @staticmethod
    def check_columns(ledger, cash, qb):
        for name, df in [("platform_ledger.csv", ledger), ("cash_statements.csv", cash), ("quickbooks_gl.csv", qb)]:
            missing = [c for c in REQUIRED_COLUMNS[name] if c not in df.columns]
            if missing:
                raise ValueError(f"{name} is missing required columns: {missing}")

    def clean(self, ledger, cash, qb, prior, month):
        cl = DataCleaner(month)
        L, C, Q = cl.clean_ledger(ledger), cl.clean_cash(cash), cl.clean_qb(qb)
        P = DataCleaner(prev_month(month)).clean_ledger(prior) if prior is not None else None
        log, quarantine = cl.report()
        return L, C, Q, P, log, quarantine

    def validate(self, ledger, cash, qb, month):
        """Checks run AFTER cleaning: anything still odd is flagged, not hidden."""
        issues = []
        for name, df in [("platform_ledger.csv", ledger), ("cash_statements.csv", cash), ("quickbooks_gl.csv", qb)]:
            issues.append({"file": name, "check": "clean rows", "result": f"{len(df):,}", "status": "OK"})
        checks = [
            ("platform_ledger.csv", "duplicate txn_id", int(ledger["txn_id"].duplicated().sum())),
            ("platform_ledger.csv", "dates outside month", int((ledger["txn_date"].dt.strftime("%Y-%m") != month).sum())),
            ("platform_ledger.csv", "zero amounts", int((ledger["amount"] == 0).sum())),
            ("cash_statements.csv", "duplicate stmt_id", int(cash["stmt_id"].duplicated().sum())),
            ("cash_statements.csv", "dates outside month", int((cash["value_date"].dt.strftime("%Y-%m") != month).sum())),
            ("quickbooks_gl.csv", "duplicate qb_txn_id", int(qb["qb_txn_id"].duplicated().sum())),
        ]
        for f, c, n in checks:
            issues.append({"file": f, "check": c, "result": f"{n:,}", "status": "OK" if n == 0 else "CHECK"})
        return issues

    # ------------------------------------------------------------------ 2-3. mask + standardize
    def standardize(self, ledger, cash, qb, prior, month):
        peg = self.cfg.peg
        L = self.masker.mask_ledger(ledger)
        L["is_prior"] = 0
        if prior is not None and len(prior):
            P = self.masker.mask_ledger(prior)
            P["txn_date_dt"] = pd.to_datetime(P["txn_date"])
            P = P[P["txn_date_dt"] >= P["txn_date_dt"].max() - pd.Timedelta(days=self.cfg.candidate_window_days)]
            P = P.drop(columns=["txn_date_dt"])
            P["is_prior"] = 1
            L = pd.concat([L, P], ignore_index=True)
        L["txn_date"] = pd.to_datetime(L["txn_date"])
        L["sign"] = np.where(L["txn_type"].eq("SUBSCRIPTION"), 1, -1)
        L["fx"] = np.where(L["currency"].isin(["USD", "USDC"]), peg, 1.0)
        L["expected_aed"] = (L["amount"].astype(float) * L["fx"] * L["sign"]).round(2)
        L["source"] = L["payment_rail"].map(RAIL_TO_SOURCE)
        L = L.reset_index(drop=True)
        L["lid"] = L.index

        C = self.masker.mask_cash(cash)
        C["value_date"] = pd.to_datetime(C["value_date"])
        C["amount_aed"] = (C["amount"].astype(float) * np.where(C["currency"].eq("USDC"), peg, 1.0)).round(2)
        C["ref"] = C["description"].fillna("").str.extract(REF_RE, expand=False)
        C["sign"] = np.sign(C["amount_aed"]).astype(int)
        C = C.reset_index(drop=True)
        C["cid"] = C.index

        Q = self.masker.mask_qb(qb)
        Q["stmt_id"] = Q["memo"].str.extract(r"(STMT-\d{4}-\d{6})", expand=False)
        Q["amount_aed"] = Q["amount_aed"].astype(float)
        return L, C, Q

    # ------------------------------------------------------------------ 4. leg 1 matching
    def _tol(self, expected_abs, is_usd):
        c = self.cfg
        pct = c.amount_tol_pct + np.where(is_usd, c.fx_tol_pct, 0.0)
        return np.maximum(c.amount_tol_aed, expected_abs * pct / 100.0)

    def _within(self, pairs):
        diff = (pairs["amount_aed"].abs() - pairs["expected_aed"].abs()).abs()
        tol = self._tol(pairs["expected_aed"].abs(), pairs["currency"].eq("USD"))
        gap = (pairs["value_date"] - pairs["txn_date"]).dt.days
        return (diff <= tol) & (gap >= -1) & (gap <= self.cfg.date_window_days), gap, diff

    def _greedy_assign(self, pairs, L, C, status):
        """Take candidate pairs best-first; each ledger row and cash line is used once."""
        if pairs.empty:
            return
        pairs = pairs.sort_values(["_score", "lid"])
        used_l, used_c, chosen = set(), set(), []
        for lid, cid in zip(pairs["lid"].to_numpy(), pairs["cid"].to_numpy()):
            if lid in used_l or cid in used_c:
                continue
            used_l.add(lid)
            used_c.add(cid)
            chosen.append((lid, cid))
        if not chosen:
            return
        sel = pd.DataFrame(chosen, columns=["lid", "cid"])
        L.loc[sel["lid"], "status"] = np.where(L.loc[sel["lid"], "is_prior"].eq(1), "PRIOR_MONTH_CLEARED", status)
        L.loc[sel["lid"], "cid"] = sel["cid"].to_numpy()
        C.loc[sel["cid"], "status"] = np.where(L.loc[sel["lid"], "is_prior"].to_numpy() == 1,
                                               "PRIOR_MONTH_TIMING_CLEARED", status)
        C.loc[sel["cid"], "lid"] = sel["lid"].to_numpy()

    def match_leg1(self, L, C):
        L["status"], L["cid"] = "OPEN", np.nan
        C["status"], C["lid"] = "OPEN", np.nan
        cols_l = ["lid", "txn_date", "expected_aed", "currency", "source", "sign", "investor_token", "reference"]
        cols_c = ["cid", "value_date", "amount_aed", "source", "sign", "counterparty_token", "ref"]

        def open_l():
            return L.loc[L["status"].eq("OPEN"), cols_l]

        def open_c():
            return C.loc[C["status"].eq("OPEN"), cols_c]

        # Pass 1: exact reference, inside tolerance
        p = open_l().merge(open_c(), left_on=["reference", "source", "sign"], right_on=["ref", "source", "sign"])
        ok, gap, diff = self._within(p)
        p = p[ok].assign(_score=diff[ok] + gap[ok].abs() * 0.01)
        self._greedy_assign(p, L, C, "MATCHED_REF")

        # Pass 2: same investor token + amount/date inside tolerance (reference missing or mistyped)
        a, b = open_l(), open_c()
        p = a.merge(b, left_on=["investor_token", "source", "sign"], right_on=["counterparty_token", "source", "sign"])
        if len(p):
            ok, gap, diff = self._within(p)
            p = p[ok].assign(_score=diff[ok] + gap[ok].abs() * 0.01)
            self._greedy_assign(p, L, C, "MATCHED_INVESTOR")

        # Pass 3: amount + date only, and only when the match is unique on both sides
        a, b = open_l(), open_c()
        p = a.merge(b, on=["source", "sign"]) if self.cfg.allow_amount_date_match else a.iloc[0:0]
        if len(p):
            ok, gap, diff = self._within(p)
            p = p[ok]
            p = p[p.groupby("lid")["cid"].transform("size").eq(1) & p.groupby("cid")["lid"].transform("size").eq(1)]
            self._greedy_assign(p.assign(_score=0.0), L, C, "MATCHED_AMOUNT_DATE")

        # Prior-month rows were only there to clear late settlements: drop the rest
        L.drop(L.index[L["is_prior"].eq(1) & L["status"].eq("OPEN")], inplace=True)

        # Pass 4: candidate search for what is left -> exceptions with the most likely cash line
        self._candidate_search(L, C)

        # Cash lines nobody claimed
        rest = C["status"].eq("OPEN")
        is_charge = C["description"].fillna("").str.contains("CHARGE|FEE|COMMISSION|MAINTENANCE", case=False)
        C.loc[rest & is_charge, "status"] = "BANK_CHARGE"
        C.loc[rest & ~is_charge & (C["amount_aed"] > 0), "status"] = "UNIDENTIFIED_RECEIPT"
        C.loc[rest & ~is_charge & (C["amount_aed"] <= 0), "status"] = "UNIDENTIFIED_PAYMENT"
        return L, C

    def _candidate_search(self, L, C):
        c = self.cfg
        cur = L[L["is_prior"].eq(0)]
        open_idx = cur.index[cur["status"].eq("OPEN")]
        rows = []
        Cv = C[["cid", "value_date", "amount_aed", "source", "sign", "counterparty_token", "description", "status"]]
        for i in open_idx:
            r = L.loc[i]
            exp = abs(r["expected_aed"])
            gap = (Cv["value_date"] - r["txn_date"]).dt.days
            ratio = (Cv["amount_aed"].abs() - exp) / exp * 100
            m = (Cv["source"].eq(r["source"]) & Cv["sign"].eq(r["sign"]) & gap.between(-3, c.candidate_window_days)
                 & ratio.abs().le(c.candidate_amount_pct))
            cand = Cv[m]
            if cand.empty:
                rows.append({"lid": i, "cid": np.nan, "score": 0.0})
                continue
            sim = cand["description"].map(lambda d: ref_similarity(r["reference"], d)).to_numpy()
            tok = (cand["counterparty_token"].eq(r["investor_token"]) & cand["counterparty_token"].ne("")).to_numpy()
            rat = np.abs(ratio[m].to_numpy())
            # a candidate needs evidence: near-identical reference, same investor with a close amount, or near-identical amount
            # (sequential references are one digit apart, so a one-typo match also needs a close amount)
            evidence = (sim >= 100) | ((sim >= 75) & (rat <= 10)) | (tok & (rat <= 50)) | (rat <= 1.0)
            if not evidence.any():
                rows.append({"lid": i, "cid": np.nan, "score": 0.0})
                continue
            cand, sim, tok, rat = cand[evidence], sim[evidence], tok[evidence], rat[evidence]
            g = np.abs(gap[m].to_numpy()[evidence])
            closeness = 1 - np.minimum(1, rat / 100)
            free = cand["status"].eq("OPEN").to_numpy()
            score = sim + 40 * tok + 30 * closeness - 0.5 * g + 15 * free
            j = int(np.argmax(score))
            rows.append({"lid": i, "cid": int(cand["cid"].iloc[j]), "score": float(score[j])})
        cs = pd.DataFrame(rows, columns=["lid", "cid", "score"]).sort_values("score", ascending=False)
        claimed = set()
        for lid, cid, score in cs.itertuples(index=False):
            L.loc[lid, "status"] = "EXCEPTION"
            if pd.isna(cid):
                continue
            cid = int(cid)
            L.loc[lid, "cand_cid"] = cid
            already = C.loc[cid, "status"] != "OPEN" or cid in claimed
            L.loc[lid, "candidate_already_matched"] = int(already)
            if not already and score >= 60:
                claimed.add(cid)
                L.loc[lid, "cid"] = cid
                C.loc[cid, "status"] = "EXCEPTION_PAIR"
                C.loc[cid, "lid"] = lid

    # ------------------------------------------------------------------ 5. features
    def build_features(self, L, C, month):
        exc = L[L["status"].eq("EXCEPTION")].copy()
        if "cand_cid" not in exc:
            exc["cand_cid"] = np.nan
        if "candidate_already_matched" not in exc:
            exc["candidate_already_matched"] = 0
        cand = C.set_index("cid")
        has = exc["cand_cid"].notna()
        cc = exc.loc[has, "cand_cid"].astype(int)
        exc["cand_stmt_id"] = None
        exc["cand_amount_aed"] = np.nan
        exc["cand_value_date"] = pd.NaT
        exc.loc[has, "cand_stmt_id"] = cand.loc[cc, "stmt_id"].to_numpy()
        exc.loc[has, "cand_amount_aed"] = cand.loc[cc, "amount_aed"].to_numpy()
        exc.loc[has, "cand_value_date"] = cand.loc[cc, "value_date"].to_numpy()
        desc = pd.Series("", index=exc.index)
        desc.loc[has] = cand.loc[cc, "description"].fillna("").to_numpy()
        ctok = pd.Series("", index=exc.index)
        ctok.loc[has] = cand.loc[cc, "counterparty_token"].fillna("").to_numpy()

        exp_abs = exc["expected_aed"].abs()
        diff = exc["cand_amount_aed"].abs() - exp_abs
        month_end = pd.Timestamp(month) + pd.offsets.MonthEnd(0)
        cur = L[L["is_prior"].eq(0)]
        key = cur["investor_token"] + "|" + cur["expected_aed"].astype(str)
        counts = key.value_counts()
        refc = cur["reference"].value_counts()

        f = pd.DataFrame(index=exc.index)
        f["amount_aed_log"] = np.log10(exp_abs.clip(lower=1))
        f["has_candidate"] = has.astype(int)
        f["ref_similarity"] = [ref_similarity(r, d) for r, d in zip(exc["reference"], desc)]
        f["token_match"] = ((ctok == exc["investor_token"]) & (ctok != "")).astype(int)
        f["diff_pct"] = (diff / exp_abs * 100).round(4)
        f["abs_diff_aed"] = diff.abs().where(has, exp_abs)
        f["diff_is_round"] = ((((diff.abs() * 2).round(2) % 5).abs() < 0.011) & (diff.abs() > 0.01)).astype(int).where(has, 0)
        f["date_gap_days"] = (pd.to_datetime(exc["cand_value_date"]) - exc["txn_date"]).dt.days
        f["days_to_month_end"] = (month_end - exc["txn_date"]).dt.days
        f["candidate_already_matched"] = exc["candidate_already_matched"].fillna(0).astype(int)
        f["same_inv_amount_count"] = (exc["investor_token"] + "|" + exc["expected_aed"].astype(str)).map(counts).fillna(1)
        f["same_ref_count"] = exc["reference"].map(refc).fillna(1)
        f["is_usd"] = exc["currency"].eq("USD").astype(int)
        f["is_usdc"] = exc["currency"].eq("USDC").astype(int)
        f["rail_bank"] = exc["payment_rail"].eq("BANK").astype(int)
        f["rail_card"] = exc["payment_rail"].eq("CARD").astype(int)
        f["type_subscription"] = exc["txn_type"].eq("SUBSCRIPTION").astype(int)
        f["type_redemption"] = exc["txn_type"].eq("REDEMPTION").astype(int)
        f["type_distribution"] = exc["txn_type"].eq("DISTRIBUTION").astype(int)

        keep = ["txn_id", "txn_date", "txn_type", "investor_token", "asset_code", "currency", "amount",
                "payment_rail", "reference", "expected_aed", "cand_stmt_id", "cand_amount_aed", "cand_value_date"]
        out = pd.concat([exc[keep], f[FEATURES]], axis=1).reset_index(drop=True)
        out["impact_aed"] = np.where(out["has_candidate"].eq(1) & out["candidate_already_matched"].eq(0),
                                     out["abs_diff_aed"], out["expected_aed"].abs()).round(2)
        return out

    # ------------------------------------------------------------------ 7. leg 2: cash vs QuickBooks
    def match_leg2(self, C, Q):
        m = C[["stmt_id", "value_date", "source", "description", "amount_aed"]].merge(
            Q[["qb_txn_id", "stmt_id", "account", "amount_aed"]], on="stmt_id", how="outer",
            suffixes=("_cash", "_qb"), indicator=True)
        m["qb_status"] = np.select(
            [m["_merge"].eq("left_only"), m["_merge"].eq("right_only"),
             (m["amount_aed_cash"] - m["amount_aed_qb"]).abs() > 0.01],
            ["NOT_BOOKED_IN_QB", "QB_ENTRY_WITHOUT_CASH_LINE", "QB_AMOUNT_MISMATCH"], "BOOKED_OK")
        manual = Q[Q["stmt_id"].isna()][["qb_txn_id", "account", "amount_aed", "memo"]].rename(
            columns={"amount_aed": "amount_aed_qb"})
        manual["qb_status"] = "QB_ENTRY_WITHOUT_CASH_LINE"
        m = pd.concat([m[m["stmt_id"].notna()], manual], ignore_index=True).drop(columns=["_merge"])
        m["difference_aed"] = m["amount_aed_cash"].fillna(0) - m["amount_aed_qb"].fillna(0)
        return m

    # ------------------------------------------------------------------ 8. summarize
    def summarize(self, L, C, exc, qbm):
        cur = L[L["is_prior"].eq(0)]
        cash_by_cid = C.set_index("cid")["amount_aed"]
        paired = cur[cur["cid"].notna()]
        p_diff = paired["expected_aed"] - paired["cid"].astype(int).map(cash_by_cid)
        matched = paired["status"].str.startswith("MATCHED")
        rows = [
            ("Platform ledger: expected net cash", cur["expected_aed"].sum()),
            ("Cash statements: actual net cash", C["amount_aed"].sum()),
        ]
        gap = rows[0][1] - rows[1][1]
        expl = [
            ("Rounding / within-tolerance differences on matched items", p_diff[matched].sum()),
            ("Differences on exception pairs (FX, fees, short payments, miskeys)", p_diff[~matched].sum()),
            ("Ledger items with no cash yet (timing, not received, duplicates)", cur.loc[cur["cid"].isna(), "expected_aed"].sum()),
            ("Cash that cleared prior-month ledger items", -C.loc[C["status"].eq("PRIOR_MONTH_TIMING_CLEARED"), "amount_aed"].sum()),
            ("Unidentified receipts and payments", -C.loc[C["status"].str.startswith("UNIDENTIFIED"), "amount_aed"].sum()),
            ("Bank charges not in the platform", -C.loc[C["status"].eq("BANK_CHARGE"), "amount_aed"].sum()),
        ]
        unexplained = gap - sum(v for _, v in expl)
        tie1 = pd.DataFrame(rows + [("Difference to explain", gap)] + expl + [("UNEXPLAINED (must be 0.00)", unexplained)],
                            columns=["line", "amount_aed"])
        tie1["amount_aed"] = tie1["amount_aed"].round(2) + 0.0  # +0.0 turns -0.00 into 0.00

        cash_tot, qb_tot = C["amount_aed"].sum(), qbm["amount_aed_qb"].sum()
        nb = qbm.loc[qbm["qb_status"].eq("NOT_BOOKED_IN_QB"), "difference_aed"].sum()
        wo = qbm.loc[qbm["qb_status"].eq("QB_ENTRY_WITHOUT_CASH_LINE"), "difference_aed"].sum()
        mm = qbm.loc[qbm["qb_status"].eq("QB_AMOUNT_MISMATCH"), "difference_aed"].sum()
        rd = qbm.loc[qbm["qb_status"].eq("BOOKED_OK"), "difference_aed"].sum()
        g2 = cash_tot - qb_tot
        tie2 = pd.DataFrame([
            ("Cash statements: net movement", cash_tot), ("QuickBooks cash accounts: net movement", qb_tot),
            ("Difference to explain", g2), ("Cash lines not booked in QuickBooks", nb),
            ("QuickBooks entries with no cash line", wo), ("Amount mismatches", mm),
            ("USDC conversion rounding (max AED0.01 per line)", rd),
            ("UNEXPLAINED (must be 0.00)", g2 - nb - wo - mm - rd)], columns=["line", "amount_aed"])
        tie2["amount_aed"] = tie2["amount_aed"].round(2) + 0.0

        n = len(cur)
        k = {
            "ledger_txns": int(n), "cash_lines": int(len(C)),
            "auto_matched": int(matched.sum()),
            "auto_match_rate": round(100 * matched.sum() / n, 1) if n else 0.0,
            "exceptions": int(len(exc)),
            "cash_only_items": int(C["status"].isin(["UNIDENTIFIED_RECEIPT", "UNIDENTIFIED_PAYMENT", "BANK_CHARGE"]).sum()),
            "prior_month_cleared": int(C["status"].eq("PRIOR_MONTH_TIMING_CLEARED").sum()),
            "qb_issues": int((~qbm["qb_status"].eq("BOOKED_OK")).sum()),
            "unexplained_leg1": round(float(unexplained), 2) + 0.0, "unexplained_leg2": round(float(g2 - nb - wo - mm - rd), 2) + 0.0,
        }
        if "needs_review" in exc:
            k["needs_review"] = int(exc["needs_review"].sum())
            k["auto_explained"] = int((~exc["needs_review"]).sum())
            k["value_needing_review_aed"] = round(float(exc.loc[exc["needs_review"], "impact_aed"].sum()), 2)
        return tie1, tie2, k

    # ------------------------------------------------------------------ orchestration
    def run_frames(self, ledger, cash, qb, prior=None, month=None) -> ReconResult:
        t = {}
        t0 = time.perf_counter()
        if month is None:
            yymm = str(cash["stmt_id"].astype(str).str[5:9].mode()[0])
            month = f"20{yymm[:2]}-{yymm[2:]}"
        self.check_columns(ledger, cash, qb)
        ledger, cash, qb, prior, clog, quarantine = self.clean(ledger, cash, qb, prior, month)
        t["clean_s"] = time.perf_counter() - t0
        val = self.validate(ledger, cash, qb, month)
        t1 = time.perf_counter()
        L, C, Q = self.standardize(ledger, cash, qb, prior, month)
        t["mask_standardize_s"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        L, C = self.match_leg1(L, C)
        t["match_s"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        exc = self.build_features(L, C, month)
        if self.classifier is not None and len(exc):
            exc = self.classifier.classify(exc, self.cfg)
        t["features_classify_s"] = time.perf_counter() - t1
        qbm = self.match_leg2(C, Q)
        tie1, tie2, k = self.summarize(L, C, exc, qbm)
        k["quarantined_rows"] = int(len(quarantine))
        t["total_s"] = time.perf_counter() - t0
        return ReconResult(month, self.cfg.to_dict(), val, L, C, exc, qbm, tie1, tie2, k,
                           cleaning_log=clog, quarantine=quarantine, timings=t)

    def run(self, month: str, raw_dir="data/raw") -> ReconResult:
        ledger, cash, qb, prior = self.load_month(month, raw_dir)
        return self.run_frames(ledger, cash, qb, prior, month)

    @staticmethod
    def export(res: ReconResult, out_dir="outputs"):
        d = Path(out_dir) / res.month
        d.mkdir(parents=True, exist_ok=True)
        res.exceptions.to_csv(d / "exception_queue.csv", index=False)
        res.cash[res.cash["status"].isin(["UNIDENTIFIED_RECEIPT", "UNIDENTIFIED_PAYMENT", "BANK_CHARGE"])].to_csv(
            d / "cash_only_items.csv", index=False)
        res.qb[res.qb["qb_status"].ne("BOOKED_OK")].to_csv(d / "quickbooks_issues.csv", index=False)
        res.tieout_cash.to_csv(d / "tieout_ledger_vs_cash.csv", index=False)
        res.tieout_qb.to_csv(d / "tieout_cash_vs_quickbooks.csv", index=False)
        pd.DataFrame([res.kpis]).to_csv(d / "kpis.csv", index=False)
        res.cleaning_log.to_csv(d / "cleaning_log.csv", index=False)
        res.quarantine.to_csv(d / "quarantine.csv", index=False)
        return d
