"""Builds notebooks/Recon_Walkthrough_Colab.ipynb (run once; the notebook is committed)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# Investor Cash Reconciliation: AI Exception Triage (Colab walkthrough)
**Problem:** an investment platform must prove every investor subscription, redemption and distribution in its
**platform ledger** matches real cash in the **bank / card PSP / USDC custody wallet**, and that both match
**QuickBooks**. Done by hand that is about 1,100 transactions a month across 3 systems, with days of ticking and chasing.

**This notebook:** cleans the messy exports → masks personal data → matches → classifies every exception with XGBoost
(with reasons) → ties out to zero → runs again on next month's files with no code changes.

*All data is synthetic. No real company or investor data.*"""),
    md("## 0. Setup\nRun this cell. It gets the project code from GitHub (or lets you upload the project zip)."),
    code("""import os, subprocess, sys, glob
REPO_URL = "https://github.com/pplopez3023-tech/investor-cash-recon-ai.git"   # <- change to your repo

if os.path.isdir("recon"):
    pass                                              # already inside the project
elif os.path.isdir("investor-cash-recon-ai"):
    os.chdir("investor-cash-recon-ai")
else:
    r = subprocess.run(["git", "clone", "-q", REPO_URL], capture_output=True, text=True)
    if r.returncode == 0:
        os.chdir("investor-cash-recon-ai")
    else:                                             # fallback: upload the zip
        from google.colab import files
        up = files.upload()
        zipname = list(up)[0]
        subprocess.run(["unzip", "-q", "-o", zipname])
        os.chdir(glob.glob("investor-cash-recon-ai*")[0] if not os.path.isdir("recon") else ".")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "xgboost", "rapidfuzz", "plotly"])
print("Working folder:", os.getcwd())"""),
    md("## 1. Look at the raw exports first\nBefore writing any cleaning code, look at what is actually wrong in the data."),
    code("""import pandas as pd
pd.set_option("display.max_columns", 20); pd.set_option("display.width", 200)
raw = pd.read_csv("data/raw/2026-11/platform_ledger.csv", dtype=str)
messy = raw[raw["txn_date"].str.contains("/|[A-Za-z]|:", na=True) | raw["amount"].str.contains("[A-Za-z,]", na=True)
            | ~raw["txn_type"].isin(["SUBSCRIPTION", "REDEMPTION", "DISTRIBUTION"]) | raw["currency"].isna()]
print(f"{len(raw):,} raw rows, {len(messy):,} with at least one visible problem, {raw.duplicated().sum()} exact repeats")
messy[["txn_id", "txn_date", "txn_type", "currency", "amount", "payment_rail", "reference"]].head(12)"""),
    md("""## 2. Cleaning logic (decided BEFORE coding)
Full rules with reasons: `CLEANING_RULES.md`. The principle is **never guess money**: fix only what is certain,
and quarantine the rest with a reason.

| Problem | Example | Rule | Why |
|---|---|---|---|
| **Dates**, mixed formats | `03-Nov-2026`, `2026/11/03`, `2026-11-03 14:22` | Parse with an explicit format list | One date type for settlement windows and cut-off |
| **Dates**, DD/MM vs MM/DD | `11/07/2026` in the November file | UAE day-first; if that falls outside the month but month-first fits, use month-first and log it | One source system exports US format |
| **Dates**, blank | — | Quarantine | Cut-off can't be guessed |
| **Nulls**, amount | — | Quarantine | Nothing to reconcile |
| **Nulls**, currency | blank on USDC rail / on bank rail | USDC rail → USDC; bank/card → quarantine | AED vs USD is a 3.67x difference |
| **Nulls**, reference | — | Keep as NO-REF | Matching falls back to investor + amount |
| **Text errors**, categories | `SUBSCRIPTN`, `Sub`, `Dhs`, `US$`, `Bank Transfer` | Trim, upper-case, synonym map, fuzzy match | Same meaning, different spelling |
| **Text errors**, amounts | `AED 51,000.00`, `(1,250.00)` | Strip text and commas; brackets = negative | Accounting formats |
| **Repeats** | the same row twice | Remove exact repeats; same ID with different values → quarantine | Double export vs real conflict |
| **Business duplicates** | two IDs, one payment | **Not removed here.** Flagged later as an exception | May mean units allocated twice |"""),
    code("""from recon.cleaning import DataCleaner
cleaner = DataCleaner(month="2026-11")
clean_ledger = cleaner.clean_ledger(pd.read_csv("data/raw/2026-11/platform_ledger.csv"))
log, quarantine = cleaner.report()
log[log["rows_affected"] > 0]"""),
    code("""print(quarantine[["file", "quarantine_reason"]].value_counts(), "\\n")
print(clean_ledger.dtypes)
clean_ledger.drop(columns=["investor_name", "investor_email", "investor_iban"]).head(10)   # clean DataFrame (PII hidden)"""),
    md("""## 3. The reusable pipeline (`ReconPipeline` class)
One class, one stage per method: **clean → validate → mask PII → standardize to AED → match (4 passes) →
features → classify (XGBoost) → match to QuickBooks → tie-outs**. Settings live in `ReconConfig`, so a
business user can change tolerances without touching code."""),
    code("""from recon.pipeline import ReconPipeline, discover_months
from recon.model import ExceptionClassifier
from recon.config import ReconConfig

pipe = ReconPipeline(ReconConfig(), classifier=ExceptionClassifier.load("models"))
res = pipe.run("2026-11")
print({k: res.kpis[k] for k in ["ledger_txns", "auto_match_rate", "exceptions", "needs_review", "auto_explained", "quarantined_rows"]})
res.tieout_cash"""),
    code("""res.tieout_qb   # cash vs QuickBooks, must also be 0.00 unexplained"""),
    code("""cols = ["txn_id", "investor_token", "payment_rail", "expected_aed", "cand_amount_aed",
        "predicted_type", "confidence", "risk_score", "needs_review", "top_reasons", "suggested_action"]
res.exceptions.sort_values("risk_score", ascending=False)[cols].head(10)"""),
    md("""## 4. Next month, no code changes
December's three files were simply dropped into `data/raw/2026-12/`. The pipeline finds every month folder, picks up
the previous month's ledger to clear late settlements, and runs the same way."""),
    code("""summary = []
for m in discover_months("data/raw"):
    r = pipe.run(m)
    summary.append({"month": m, **{k: r.kpis[k] for k in ["ledger_txns", "auto_match_rate", "exceptions",
                    "needs_review", "prior_month_cleared", "unexplained_leg1", "unexplained_leg2"]},
                    "seconds": round(r.timings["total_s"], 2)})
pd.DataFrame(summary)"""),
    md("""## 5. Model choice: accuracy vs interpretability (for a CFO)
Trained on Aug–Oct resolved exceptions, tested on **November, which the model never saw**."""),
    code("""import json
m = json.load(open("models/metrics.json"))
pd.DataFrame(m["models"]).T"""),
    code("""pd.DataFrame(m["xgb_per_class"]).T[["precision", "recall", "f1-score", "support"]]"""),
    md("""**Why XGBoost + SHAP for a CFO audience:** it beats the rules an accountant would write, and logistic regression,
on the unseen month. Each prediction still comes with its top reasons (SHAP values), a confidence score and a
transparent risk formula. **Limitations:** FEE vs FX on USD transfers is the weakest call. The test set is
small (one month). The model ranks and explains but never posts entries; duplicates, errors and material items
always go to a person."""),
    md("## 6. Scalability: what if the data doubles?"),
    code("""pd.DataFrame(json.load(open("benchmarks/benchmarks.json")))"""),
    md("""Doubling volume roughly doubles run time (about 1.3s): linear and safe. Memory is the first thing to break, at around 10x
(the amount + date pass compares all open lines). The fix is to compare within date/amount buckets, store history
in a database, and run the pipeline as a nightly job.

**Interactive app (live):** https://investor-cash-recon-ai-dfbdsfz5gqy7f3emgnpnrf.streamlit.app
— sliders for tolerances and review rules, light/dark switch, live Analyst → Skeptic → CFO agent run, and AI Q&A.
**Code:** https://github.com/pplopez3023-tech/investor-cash-recon-ai"""),
]
nb["cells"] = cells
nb["metadata"]["colab"] = {"provenance": []}
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nbf.write(nb, "notebooks/Recon_Walkthrough_Colab.ipynb")
print("notebook written")
