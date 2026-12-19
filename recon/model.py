"""
ExceptionClassifier: XGBoost model that labels each reconciliation exception
(TIMING, FX, FEE, DUPLICATE, POSSIBLE_ERROR), gives a confidence, a risk score,
the top reasons behind each call, and a suggested action / journal entry.

Why XGBoost for a CFO audience:
  * accurate on small, tabular, messy finance data (hundreds of labelled items)
  * every prediction is explained with SHAP values (XGBoost computes them natively
    via pred_contribs=True), so each flag comes with "why", which audit needs
  * the risk score and review rules are plain, written formulas on top of the model
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import EXCEPTION_TYPES
from .pipeline import FEATURES

FEATURE_LABELS = {
    "amount_aed_log": "Transaction size",
    "has_candidate": "Likely cash line found",
    "ref_similarity": "Reference similarity",
    "token_match": "Same investor on both sides",
    "diff_pct": "Cash vs ledger difference (%)",
    "abs_diff_aed": "Difference (AED)",
    "diff_is_round": "Difference is a round amount",
    "date_gap_days": "Days between booking and cash",
    "days_to_month_end": "Days before month end",
    "candidate_already_matched": "Cash line already used by another entry",
    "same_inv_amount_count": "Entries with same investor + amount",
    "same_ref_count": "Times the reference is used",
    "is_usd": "USD transaction",
    "is_usdc": "USDC transaction",
    "rail_bank": "Paid by bank transfer",
    "rail_card": "Paid by card",
    "type_subscription": "Subscription",
    "type_redemption": "Redemption",
    "type_distribution": "Distribution",
}


def describe(feature, value):
    v = value
    if feature == "has_candidate":
        return "A likely cash line was found" if v else "No matching cash line in this month"
    if feature == "ref_similarity":
        return f"Reference similarity {v:.0f}%"
    if feature == "token_match":
        return "Same investor on both sides" if v else "Payer not confirmed as the same investor"
    if feature == "diff_pct":
        return "No amount to compare" if pd.isna(v) else f"Cash differs by {v:+.2f}% of the amount"
    if feature == "abs_diff_aed":
        return f"Difference / exposure AED {v:,.2f}"
    if feature == "diff_is_round":
        return "Difference is a round amount (typical bank charge)" if v else "Difference is not a round amount"
    if feature == "date_gap_days":
        return "No cash date" if pd.isna(v) else f"Cash dated {v:.0f} day(s) after booking"
    if feature == "days_to_month_end":
        return f"Booked {v:.0f} day(s) before month end"
    if feature == "candidate_already_matched":
        return "That cash line is already matched to another entry" if v else "Cash line not used elsewhere"
    if feature == "same_inv_amount_count":
        return f"{v:.0f} entries with the same investor and amount"
    if feature == "same_ref_count":
        return f"Reference appears {v:.0f} time(s) in the ledger"
    if feature == "amount_aed_log":
        return f"Size about AED {10 ** v:,.0f}"
    label = FEATURE_LABELS.get(feature, feature)
    return label if v else f"Not: {label.lower()}"


ACTIONS = {
    "TIMING": "Carry forward as reconciling item; follow up if still open after 7 days. No journal entry.",
    "FX": "Book FX difference: Dr FX loss / Cr Investor receivable AED {d:,.2f}. Review bank rate vs agreed rate.",
    "FEE": "Book bank charge: Dr Bank charges / Cr Investor receivable AED {d:,.2f}, or recover from investor per terms.",
    "DUPLICATE": "Reverse duplicate ledger entry {t}; confirm investor units were not allocated twice before closing.",
    "POSSIBLE_ERROR": "Investigate: check investor instruction, ledger amount and bank advice; hold unit allocation until resolved.",
}


class ExceptionClassifier:
    def __init__(self, params=None):
        self.params = params or dict(n_estimators=250, max_depth=4, learning_rate=0.08, subsample=0.9,
                                     colsample_bytree=0.9, min_child_weight=1, reg_lambda=1.0,
                                     objective="multi:softprob", eval_metric="mlogloss",
                                     tree_method="hist", random_state=42)
        self.classes = list(EXCEPTION_TYPES)
        self.model = None

    # ---------- training ----------
    def fit(self, X: pd.DataFrame, y: pd.Series):
        yi = y.map({c: i for i, c in enumerate(self.classes)}).astype(int)
        # balance classes so rare-but-important types (duplicates, errors) are not ignored
        freq = yi.value_counts()
        w = yi.map(lambda k: len(yi) / (len(freq) * freq[k])).to_numpy()
        self.model = xgb.XGBClassifier(**self.params, num_class=len(self.classes))
        self.model.fit(X[FEATURES], yi, sample_weight=w)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X[FEATURES])

    def predict(self, X):
        return np.array(self.classes)[self.predict_proba(X).argmax(1)]

    def contributions(self, X):
        """SHAP values: (rows, classes, features + bias)."""
        d = xgb.DMatrix(X[FEATURES])
        c = self.model.get_booster().predict(d, pred_contribs=True)
        return np.asarray(c)

    # ---------- scoring a month ----------
    def classify(self, exc: pd.DataFrame, cfg) -> pd.DataFrame:
        out = exc.copy()
        P = self.predict_proba(out)
        idx = P.argmax(1)
        out["predicted_type"] = np.array(self.classes)[idx]
        out["confidence"] = P.max(1).round(3)
        for i, c in enumerate(self.classes):
            out[f"p_{c}"] = P[:, i].round(3)
        p_err = P[:, self.classes.index("POSSIBLE_ERROR")]
        p_dup = P[:, self.classes.index("DUPLICATE")]
        # Transparent risk formula (0-100): error and duplicate likelihood + model uncertainty
        out["risk_score"] = np.clip(100 * (0.7 * p_err + 0.5 * p_dup + 0.5 * (1 - P.max(1))), 0, 100).round(0).astype(int)

        stale_timing = out["predicted_type"].eq("TIMING") & out["has_candidate"].eq(0) & (out["days_to_month_end"] > 7)
        material_pl = out["predicted_type"].isin(["FX", "FEE"]) & (out["impact_aed"] >= cfg.materiality_aed)
        out["needs_review"] = (out["risk_score"] >= cfg.risk_threshold) | stale_timing | material_pl
        out["review_reason"] = np.select(
            [out["risk_score"] >= cfg.risk_threshold, stale_timing, material_pl],
            ["Risk score at/above threshold", "Timing item open > 7 days with no cash", "P&L impact above materiality"],
            "Auto-explained")

        C = self.contributions(out)
        reasons = []
        for r in range(len(out)):
            k = idx[r]
            contrib = C[r, k, :-1]
            top = np.argsort(-contrib)[:3]
            reasons.append("; ".join(describe(FEATURES[j], out.iloc[r][FEATURES[j]]) for j in top if contrib[j] > 0))
        out["top_reasons"] = reasons
        out["suggested_action"] = [
            ACTIONS[t].format(d=float(d) if pd.notna(d) else 0.0, t=tid)
            for t, d, tid in zip(out["predicted_type"], out["impact_aed"], out["txn_id"])]
        return out

    # ---------- persistence ----------
    def save(self, folder="models"):
        p = Path(folder)
        p.mkdir(parents=True, exist_ok=True)
        self.model.save_model(p / "xgb_exception_classifier.json")
        (p / "model_meta.json").write_text(json.dumps({"classes": self.classes, "features": FEATURES,
                                                       "params": self.params}, indent=2))

    @classmethod
    def load(cls, folder="models"):
        p = Path(folder)
        meta = json.loads((p / "model_meta.json").read_text())
        obj = cls(meta["params"])
        obj.classes = meta["classes"]
        obj.model = xgb.XGBClassifier()
        obj.model.load_model(p / "xgb_exception_classifier.json")
        return obj


def rules_baseline(X: pd.DataFrame, date_window=3) -> np.ndarray:
    """What a sharp accountant would write as IF rules. The model has to beat this."""
    out = []
    for _, r in X.iterrows():
        if r["has_candidate"] == 0:
            out.append("TIMING" if r["days_to_month_end"] <= 7 else "POSSIBLE_ERROR")
        elif r["candidate_already_matched"] == 1 or r["same_inv_amount_count"] > 1:
            out.append("DUPLICATE")
        elif r["is_usd"] == 1 and 0.25 <= abs(r["diff_pct"]) <= 2:
            out.append("FX")
        elif r["diff_is_round"] == 1 and r["abs_diff_aed"] <= 200:
            out.append("FEE")
        elif r["date_gap_days"] > date_window:
            out.append("TIMING")
        else:
            out.append("POSSIBLE_ERROR")
    return np.array(out)
