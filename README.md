# Investor Cash Reconciliation: AI Exception Triage
*A zero-to-one prototype for a digital investment platform (synthetic data).*

**The friction:** every month, finance must prove that each investor subscription, redemption and distribution in the
**platform ledger** matches real cash in the **bank, card PSP and USDC custody wallet**, and that the cash is booked in
**QuickBooks**. That is about 1,100 transactions across three systems with different formats, references investors mistype,
FX spreads, bank charges, late settlements and duplicates. Done by hand it takes about **60 hours a month** and depends on one person.

**Live app:** https://investor-cash-recon-ai-dfbdsfz5gqy7f3emgnpnrf.streamlit.app

**This prototype does it in under a second.** It cleans the exports, masks personal data, matches in four passes,
uses an **XGBoost** model to label every exception (timing, FX, fee, duplicate, possible error) with reasons,
a risk score and a suggested journal entry, proves both tie-outs to **AED 0.00 unexplained**, and runs on next
month's files with no code changes.

| Mastery criterion | Where it is |
|---|---|
| Complex problem | 3-system, multi-currency, multi-rail reconciliation (this page) |
| Data cleaning logic defined | `CLEANING_RULES.md` (rules and reasons, written first) → `recon/cleaning.py` → *Data cleaning* tab |
| Working Python code (Colab) | `notebooks/Recon_Walkthrough_Colab.ipynb` runs top to bottom and shows the clean DataFrame |
| Reusable pipeline | `recon/pipeline.py` → `ReconPipeline` class; `python scripts/run_month.py 2026-12` |
| Model trade-off | `scripts/train_model.py`, `models/metrics.json`, *Model & governance* tab |
| Interactive app | `app.py` (Streamlit): sliders for tolerances and review rules, ROI calculator, light/dark switch, live Analyst → Skeptic → CFO agent run, AI Q&A |
| Scalability | `scripts/benchmark_scale.py`, `benchmarks/benchmarks.json`, *Scale & ROI* tab |

## How it works
```
 platform_ledger.csv ─┐
 cash_statements.csv ─┼─► 1 CLEAN ─► 2 VALIDATE ─► 3 MASK PII ─► 4 STANDARDIZE (AED, signs, refs)
 quickbooks_gl.csv  ──┘        │
                         quarantine + cleaning log
 ─► 5 MATCH ledger↔cash   pass 1 exact reference · pass 2 same investor · pass 3 unique amount+date · pass 4 candidate search
 ─► 6 FEATURES (19 per exception) ─► 7 XGBOOST: type · confidence · risk · SHAP reasons · suggested action
 ─► 8 MATCH cash↔QuickBooks ─► 9 TIE-OUTS (must be 0.00) + KPIs ─► app / CSV outputs / masked brief for AI agents
```

## Run it
**Locally**
```bash
pip install -r requirements.txt
streamlit run app.py
python scripts/run_month.py 2026-12     # CLI: process a month, write outputs/2026-12/
```
**Google Colab:** [open the notebook in Colab](https://colab.research.google.com/github/pplopez3023-tech/investor-cash-recon-ai/blob/main/notebooks/Recon_Walkthrough_Colab.ipynb), then Runtime → Run all.

**Streamlit Community Cloud:** share.streamlit.io → *Create app* → pick this repo, branch `main`, file `app.py` → Deploy.

## Next month (no code changes)
1. Export the three files from the platform, bank/PSP/custody and QuickBooks.
2. Save them as `data/raw/<YYYY-MM>/platform_ledger.csv`, `cash_statements.csv`, `quickbooks_gl.csv`.
3. Run `python scripts/run_month.py`, or pick the month in the app (or upload the 3 files in the app).
The previous month's ledger is picked up automatically, so late settlements clear against it.
After review, add the resolved categories to `resolved_exceptions_log.csv` and re-run `scripts/train_model.py`.

## Security and PII
- Synthetic data only. With real data, names, emails and IBANs are replaced by salted SHA-256 tokens (`recon/masking.py`) **straight after cleaning**, before matching, outputs or any AI prompt.
- Set the salt as a secret (`PII_SALT` env var / Streamlit secrets), never in code.
- AI agents and the Q&A only receive the masked brief (totals, counts, tokens): see the *AI agent team* tab.
- The AI key is stored in Streamlit Secrets, never in the code. Each visit is limited to 15 questions and 3 agent runs, and the API account has a monthly spend limit.
- The model never posts entries or clears items; tolerances are a controlled setting.

## Model card (short)
- **Task:** classify reconciliation exceptions into 5 types. **Train:** Aug–Oct 2026 resolved log (446 items, ~3% label noise). **Test:** Nov 2026, never seen (146 items).
- **Results:** XGBoost 86% accuracy / 0.82 macro-F1 vs rules 77% / 0.70 and logistic regression 73% / 0.68.
- **Weakest:** FEE vs FX on USD transfers (both small shortfalls with the same kind of action).
- **Controls:** SHAP reasons per item, transparent risk formula, human review for duplicates, errors, stale timing and material P&L items; monthly accuracy check with a stop trigger.

## Scalability (measured)
| Volume | Ledger rows | Total time | Peak memory |
|---|---|---|---|
| 1x | 1,127 | 0.7 s | 242 MB |
| 2x | 2,241 | 1.3 s | 273 MB |
| 5x | 5,582 | 3.3 s | 472 MB |
| 10x | 10,443 | 9.1 s | 1.1 GB |

Doubling is linear and safe. At about 10x, memory breaks first (pass 3 compares all open lines; the free Streamlit tier is about 1 GB).
The fix: bucketed matching, a database for history, and a scheduled nightly job.

## Folder map
```
app.py                     Streamlit app
recon/  config.py cleaning.py masking.py pipeline.py model.py
scripts/ generate_data.py train_model.py run_month.py benchmark_scale.py build_notebook.py
data/raw/<YYYY-MM>/        three exports per month (+ resolved log for training months)
data/answer_key/           hidden truth for test months (demo only)
models/                    trained XGBoost + metrics.json
benchmarks/                scalability results
docs/                      agent prompts and agent debate
notebooks/                 Colab walkthrough
CLEANING_RULES.md          cleaning logic, written before the code
```
