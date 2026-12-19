"""Default settings. Every number here is a business assumption the user can change
(sliders in the app, or arguments in code) without touching the pipeline."""
from dataclasses import dataclass, asdict

PEG = 3.6725  # AED per USD / USDC

REQUIRED_COLUMNS = {
    "platform_ledger.csv": ["txn_id", "txn_date", "txn_type", "investor_name", "currency",
                            "amount", "payment_rail", "reference"],
    "cash_statements.csv": ["stmt_id", "value_date", "source", "description",
                            "counterparty_name", "currency", "amount"],
    "quickbooks_gl.csv": ["qb_txn_id", "txn_date", "account", "memo", "amount_aed"],
}

EXCEPTION_TYPES = ["TIMING", "FX", "FEE", "DUPLICATE", "POSSIBLE_ERROR"]


@dataclass
class ReconConfig:
    # --- matching tolerances ---
    amount_tol_aed: float = 10.0      # absolute difference accepted as a match (AED)
    amount_tol_pct: float = 0.10      # relative difference accepted as a match (%)
    fx_tol_pct: float = 0.25          # extra % allowed on USD items for bank FX spread
    date_window_days: int = 3         # value date may be this many days after the txn date
    allow_amount_date_match: bool = True  # pass 3: match on amount + date alone when unique
    # --- candidate search for items that did not match ---
    candidate_window_days: int = 20
    candidate_amount_pct: float = 95.0
    # --- review rules ---
    risk_threshold: int = 50          # risk score at/above which an item needs human review
    materiality_aed: float = 5000.0   # any exception with impact at/above this needs review
    peg: float = PEG

    def to_dict(self):
        return asdict(self)
