"""
Investor Cash Reconciliation: AI exception triage (investment platform)
Streamlit app. Run locally with:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from recon.config import EXCEPTION_TYPES, ReconConfig
from recon.model import FEATURE_LABELS, ExceptionClassifier, describe
from recon.pipeline import FEATURES, ReconPipeline, discover_months

ROOT = Path(__file__).parent
RAW, MODELS, KEY = ROOT / "data" / "raw", ROOT / "models", ROOT / "data" / "answer_key"
# Brand palette: works on both the light and the dark theme
TYPE_COLORS = {"TIMING": "#0A84FF", "FX": "#F5A524", "FEE": "#00C389", "DUPLICATE": "#A78BFA",
               "POSSIBLE_ERROR": "#FF5A5F"}
NEUTRAL = "#9AA0A6"

st.set_page_config(page_title="Investor Cash Reconciliation AI", layout="wide")


@st.cache_resource
def load_model():
    return ExceptionClassifier.load(MODELS)


@st.cache_data(show_spinner="Reconciling...")
def run_sample(month, cfg_items):
    pipe = ReconPipeline(ReconConfig(**dict(cfg_items)), classifier=load_model())
    return pipe.run(month, raw_dir=RAW)


@st.cache_data(show_spinner="Reconciling uploaded files...")
def run_upload(ledger_csv, cash_csv, qb_csv, cfg_items):
    pipe = ReconPipeline(ReconConfig(**dict(cfg_items)), classifier=load_model())
    return pipe.run_frames(pd.read_csv(ledger_csv), pd.read_csv(cash_csv), pd.read_csv(qb_csv))


def tieout_view(df):
    """Tie-out as a simple table: long labels wrap instead of being cut off."""
    v = df.rename(columns={"line": "Line", "amount_aed": "AED"}).set_index("Line")
    return v.style.format({"AED": "{:,.2f}"}).set_properties(subset=["AED"], **{"text-align": "right"})



# ------------------------------------------------------------------ AI Q&A helpers
QA_LIMIT = 15


def _secret(name):
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets file locally
        return None


AGENT_RUN_LIMIT = 3
NOT_IN_DATA = ("I couldn't find that in this app's data. I can answer questions about this month's reconciliation: "
               "the exceptions and what to review first, the tie-outs, QuickBooks gaps, the model and its limits, "
               "the controls, scalability and ROI. Try one of the example questions above.")


def _claude_stream(api_key, system, messages, max_tokens=1500):
    """Stream Claude's answer. Only masked context is ever sent."""
    import anthropic
    client = anthropic.Anthropic(api_key=api_key, timeout=60, max_retries=1)
    model = _secret("ANTHROPIC_MODEL") or "claude-sonnet-5-5"
    kwargs = dict(model=model, max_tokens=max_tokens, system=system, messages=messages)
    # Sonnet 5.5 thinks before answering by default, and thinking uses the same token budget as the answer.
    # "between_tools" switches off that up-front thinking so the whole budget goes to the visible answer.
    extra = {"thinking": {"type": "between_tools"}} if "sonnet-5-5" in model else {}
    try:
        with client.messages.stream(**kwargs, extra_body=extra) as s:
            for t in s.text_stream:
                yield t
    except anthropic.BadRequestError:
        if not extra:
            raise
        with client.messages.stream(**kwargs) as s:  # model refused the setting: use its default
            for t in s.text_stream:
                yield t


def _friendly_error(err):
    name, msg = type(err).__name__, str(err).lower()
    if name == "AuthenticationError":
        return "The AI key was rejected. The app owner needs to check it in Streamlit → Settings → Secrets."
    if "credit" in msg or "billing" in msg or "spend" in msg:
        return "The AI account is out of credit or has reached its spend limit. The app owner can top it up in the Claude Console."
    if name == "RateLimitError":
        return "Too many questions at once. Please wait 30 seconds and try again."
    if name in ("APITimeoutError", "APIConnectionError"):
        return "The AI didn't respond in time. Please try again."
    return f"The AI couldn't answer right now ({name}). Please try again in a moment."


def _render_stream(gen, holder, waiting):
    """Show a waiting note, then the text as it streams in. Returns the full text ('' if nothing came)."""
    holder.markdown(f"⏳ *{waiting}*")
    text = ""
    for chunk in gen:
        text += chunk
        holder.markdown(text + " ▌")
    if text:
        holder.markdown(text)
    return text


AGENT_SPECS = [
    ("🧮 Analyst: crunches the numbers",
     "You are a senior finance analyst at a regulated digital investment platform. Using ONLY the masked JSON "
     "(synthetic data), write: one bold headline sentence on reconciliation health, then 4 short bullets: match "
     "rate and tie-outs; the biggest exception themes with AED amounts; what needs attention first; your "
     "recommendation on replacing the manual reconciliation. Max 130 words. Write AED like AED2.45M. Never invent numbers."),
    ("🔍 Skeptic: challenges the assumptions",
     "You are an internal audit and risk lead. Challenge the analyst's assessment below using the masked JSON. "
     "Write 4 to 5 short bullets, each starting with an italic claim (e.g. *Tolerances can hide errors.*) then why "
     "it matters. Cover tolerances, model accuracy and its weakest class, duplicates (investor units allocated "
     "twice), unidentified receipts (client money) and QuickBooks gaps. End with a bold 'Conditions:' line listing "
     "3 short conditions for go-live. Max 140 words. Never invent numbers."),
    ("🧭 CFO: makes the decision",
     "You are the CFO. Read the analyst's assessment and the skeptic's critique below. First line in bold: the "
     "decision (Approve / Approve with conditions / Reject) and what exactly is approved. Then short bullets "
     "starting with bold labels: Accepted, Rejected, This month's actions, Success metric and stop trigger, ROI "
     "(use the roi_estimate in the JSON). Max 150 words. Plain English, AED like AED2.45M. Never invent numbers."),
]


def aed(x):
    x = float(x)
    if abs(x) >= 1e6:
        return f"AED{x / 1e6:,.2f}M"
    if abs(x) >= 1e3:
        return f"AED{x / 1e3:,.0f}K"
    return f"AED{x:,.0f}"


# ------------------------------------------------------------------ sidebar: data + assumptions
# ------------------------------------------------------------------ one-click light / dark switch
def _current_theme():
    try:
        return "Dark" if st.context.theme.type == "dark" else "Light"
    except Exception:
        return "Light"


def theme_switch():
    """Streamlit has no Python call to change the theme, so the switch presses the app menu's own
    Light/Dark button for the viewer (their choice is kept in their browser)."""
    if "theme_choice" not in st.session_state:
        st.session_state.theme_choice = _current_theme()
        st.session_state.theme_applied = st.session_state.theme_choice
    st.sidebar.segmented_control("Display", ["Light", "Dark"], key="theme_choice",
                                 format_func=lambda m: ("☀️ " if m == "Light" else "🌙 ") + m,
                                 selection_mode="single")
    choice = st.session_state.theme_choice or st.session_state.theme_applied
    if choice != st.session_state.theme_applied:
        st.session_state.theme_applied = choice
        components.html(f"""<script>
        (function () {{
          const doc = window.parent.document;
          const pick = () => doc.querySelector('[data-testid="stMainMenuItem-theme-{choice}"]');
          const menu = doc.querySelector('[data-testid="stMainMenuButton"]');
          if (!menu) return;
          menu.click();
          let tries = 0;
          const t = setInterval(() => {{
            const item = pick();
            if (item || ++tries > 20) {{
              clearInterval(t);
              if (item) item.click();
              // close the menu again so only the theme change is visible
              setTimeout(() => {{
                if (doc.querySelector('[data-testid="stMainMenuPopover"]')) {{
                  doc.dispatchEvent(new KeyboardEvent("keydown", {{key: "Escape", bubbles: true}}));
                }}
                setTimeout(() => {{
                  if (doc.querySelector('[data-testid="stMainMenuPopover"]')) menu.click();
                }}, 120);
              }}, 120);
            }}
          }}, 50);
        }})();
        </script>""", height=0)


theme_switch()
st.sidebar.title("Assumptions")
mode = st.sidebar.radio("Data", ["Sample month (synthetic, masked)", "Upload this month's 3 CSV files"])
uploads = None
if mode.startswith("Sample"):
    months = discover_months(RAW)
    month = st.sidebar.selectbox("Month", months, index=len(months) - 2 if len(months) > 1 else 0,
                                 help="Nov 2026 was never seen in training. Dec 2026 is the 'next month' drop-in.")
else:
    ul = st.sidebar.file_uploader("platform_ledger.csv", type="csv")
    uc = st.sidebar.file_uploader("cash_statements.csv", type="csv")
    uq = st.sidebar.file_uploader("quickbooks_gl.csv", type="csv")
    uploads = (ul, uc, uq) if all([ul, uc, uq]) else None

st.sidebar.subheader("Matching tolerances")
d = ReconConfig()
amount_tol_aed = st.sidebar.slider("Amount tolerance (AED)", 0.0, 500.0, d.amount_tol_aed, 5.0,
                                   help="Differences up to this amount are treated as a match.")
amount_tol_pct = st.sidebar.slider("Amount tolerance (%)", 0.0, 2.0, d.amount_tol_pct, 0.05)
fx_tol_pct = st.sidebar.slider("Extra FX tolerance on USD items (%)", 0.0, 2.0, d.fx_tol_pct, 0.05,
                               help="Bank FX spread accepted on USD transfers before it becomes an FX exception.")
date_window = st.sidebar.slider("Settlement window (days)", 0, 10, d.date_window_days)
allow_ad = st.sidebar.checkbox("Allow amount + date matching when no reference/investor", d.allow_amount_date_match,
                               help="Faster clearing, but can pair the wrong lines. Turn off for a stricter close.")
st.sidebar.subheader("Review rules")
risk_threshold = st.sidebar.slider("Risk score that needs human review", 0, 100, d.risk_threshold, 5)
materiality = st.sidebar.slider("Materiality for P&L items (AED)", 0, 50000, int(d.materiality_aed), 500)

cfg = ReconConfig(amount_tol_aed=amount_tol_aed, amount_tol_pct=amount_tol_pct, fx_tol_pct=fx_tol_pct,
                  date_window_days=date_window, allow_amount_date_match=allow_ad, risk_threshold=risk_threshold, materiality_aed=float(materiality))
cfg_items = tuple(sorted(cfg.to_dict().items()))

if mode.startswith("Sample"):
    res = run_sample(month, cfg_items)
elif uploads:
    res = run_upload(*uploads, cfg_items)
    month = res.month
else:
    st.info("Upload all three files to run the reconciliation, or switch to the sample month.")
    st.stop()

exc = res.exceptions
k = res.kpis

# ------------------------------------------------------------------ header
st.title("Investor Cash Reconciliation: AI Exception Triage")
st.caption(f"Platform ledger ↔ bank / card PSP / USDC custody ↔ QuickBooks · {month} · "
           f"ran in {res.timings['total_s']:.1f}s · all investor data masked (tokens, no names)")

c = st.columns(6)
c[0].metric("Ledger transactions", f"{k['ledger_txns']:,}")
c[1].metric("Auto-matched", f"{k['auto_match_rate']}%")
c[2].metric("Exceptions", f"{k['exceptions']:,}")
c[3].metric("Auto-explained", f"{k.get('auto_explained', 0):,}")
c[4].metric("Need human review", f"{k.get('needs_review', 0):,}")
c[5].metric("Value needing review", aed(k.get("value_needing_review_aed", 0)))

tabs = st.tabs(["Overview", "Exception queue", "Why was it flagged?", "Data cleaning", "QuickBooks",
                "Model & governance", "Scale & ROI", "AI agent team"])

# ------------------------------------------------------------------ 1. overview
with tabs[0]:
    a, b = st.columns(2)
    with a:
        st.subheader("Ledger vs cash: tie-out")
        st.table(tieout_view(res.tieout_cash))
    with b:
        st.subheader("Cash vs QuickBooks: tie-out")
        st.table(tieout_view(res.tieout_qb))
    if len(exc):
        a, b = st.columns(2)
        g = exc.groupby(["predicted_type", "review_reason"]).size().reset_index(name="items")
        fig = px.bar(g, x="predicted_type", y="items", color="review_reason", title="Exceptions by type and outcome",
                     category_orders={"predicted_type": EXCEPTION_TYPES},
                     color_discrete_map={"Auto-explained": NEUTRAL, "Risk score at/above threshold": "#FF5A5F",
                                         "Timing item open > 7 days with no cash": "#0A84FF",
                                         "P&L impact above materiality": "#F5A524"})
        a.plotly_chart(fig, width="stretch")
        fig = px.scatter(exc, x="impact_aed", y="risk_score", color="predicted_type", log_x=True,
                         color_discrete_map=TYPE_COLORS, hover_data=["txn_id", "confidence"],
                         title="Risk vs AED impact (each dot is one exception)")
        fig.add_hline(y=risk_threshold, line_dash="dash", annotation_text="review threshold")
        b.plotly_chart(fig, width="stretch")
    st.caption("Change a slider on the left and every number, queue and chart re-runs instantly.")

# ------------------------------------------------------------------ 2. queue
with tabs[1]:
    a, b, cc = st.columns([2, 1, 1])
    types = a.multiselect("Type", EXCEPTION_TYPES, default=EXCEPTION_TYPES)
    only_review = b.toggle("Only items needing review", value=True)
    sort_by = cc.selectbox("Sort by", ["risk_score", "impact_aed", "confidence"])
    q = exc[exc["predicted_type"].isin(types)]
    if only_review:
        q = q[q["needs_review"]]
    q = q.sort_values(sort_by, ascending=sort_by == "confidence")
    show = ["txn_id", "txn_date", "txn_type", "investor_token", "payment_rail", "currency", "amount", "expected_aed",
            "cand_stmt_id", "cand_amount_aed", "predicted_type", "confidence", "risk_score", "impact_aed",
            "review_reason", "top_reasons", "suggested_action"]
    st.dataframe(q[show], hide_index=True, width="stretch",
                 column_config={"risk_score": st.column_config.ProgressColumn("risk", min_value=0, max_value=100),
                                "confidence": st.column_config.NumberColumn(format="%.2f")})
    st.download_button("Download queue (CSV)", q[show].to_csv(index=False), f"exception_queue_{month}.csv")
    cash_only = res.cash[res.cash["status"].isin(["UNIDENTIFIED_RECEIPT", "UNIDENTIFIED_PAYMENT", "BANK_CHARGE"])]
    with st.expander(f"Cash with no ledger entry ({len(cash_only)})"):
        st.dataframe(cash_only[["stmt_id", "value_date", "source", "description", "amount_aed", "status"]],
                     hide_index=True, width="stretch")

# ------------------------------------------------------------------ 3. explain
with tabs[2]:
    if len(exc):
        pick = st.selectbox("Exception", exc.sort_values("risk_score", ascending=False)["txn_id"])
        row = exc[exc["txn_id"] == pick].iloc[0]
        a, b = st.columns([1, 2])
        a.markdown(f"**{row['predicted_type']}** · confidence {row['confidence']:.0%} · risk {row['risk_score']}")
        a.markdown(f"**Why:** {row['top_reasons']}")
        a.markdown(f"**Suggested action:** {row['suggested_action']}")
        a.markdown(f"**Review:** {row['review_reason']}")
        probs = pd.DataFrame({"type": EXCEPTION_TYPES, "probability": [row[f"p_{t}"] for t in EXCEPTION_TYPES]})
        a.plotly_chart(px.bar(probs, x="probability", y="type", orientation="h", color="type",
                              color_discrete_map=TYPE_COLORS, title="Model probabilities").update_layout(showlegend=False),
                       width="stretch")
        model = load_model()
        contrib = model.contributions(exc[exc["txn_id"] == pick])[0, EXCEPTION_TYPES.index(row["predicted_type"]), :-1]
        sh = pd.DataFrame({"feature": [describe(f, row[f]) for f in FEATURES],
                           "contribution": contrib})
        sh = sh.reindex(sh["contribution"].abs().sort_values(ascending=False).index).head(8).iloc[::-1]
        fig = go.Figure(go.Bar(x=sh["contribution"], y=sh["feature"], orientation="h",
                               marker_color=np.where(sh["contribution"] > 0, "#FF5A5F", "#0A84FF")))
        fig.update_layout(title=f"SHAP: what pushed this item towards {row['predicted_type']} (red) or away (blue)",
                          height=420, margin=dict(l=10, r=10))
        b.plotly_chart(fig, width="stretch")
        with b.expander("Ledger vs cash detail"):
            st.json({c_: (str(row[c_]) if not isinstance(row[c_], (int, float, np.number)) else float(row[c_]))
                     for c_ in ["txn_id", "reference", "txn_date", "expected_aed", "cand_stmt_id", "cand_amount_aed",
                                "cand_value_date"]})

# ------------------------------------------------------------------ 4. cleaning
with tabs[3]:
    st.subheader("What the cleaning stage did")
    st.caption("Rules are written in CLEANING_RULES.md before any code. Money is never guessed: rows that "
               "can't be fixed with certainty go to quarantine with a reason.")
    cl = res.cleaning_log
    st.dataframe(cl[cl["rule"] != "clean rows out"], hide_index=True, width="stretch")
    a, b = st.columns(2)
    a.subheader(f"Quarantine ({len(res.quarantine)})")
    qcols = [c_ for c_ in ["file", "quarantine_reason", "txn_id", "stmt_id", "txn_date", "value_date", "amount",
                           "currency", "payment_rail"] if c_ in res.quarantine.columns]
    a.dataframe(res.quarantine[qcols], hide_index=True, width="stretch")
    b.subheader("Checks after cleaning")
    b.dataframe(pd.DataFrame(res.validation), hide_index=True, width="stretch")
    st.subheader("Clean ledger (masked)")
    st.dataframe(res.ledger[res.ledger["is_prior"].eq(0)][["txn_id", "txn_date", "txn_type", "investor_token",
                                                           "asset_code", "currency", "amount", "payment_rail",
                                                           "reference", "expected_aed", "status"]].head(200),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ 5. quickbooks
with tabs[4]:
    issues = res.qb[res.qb["qb_status"] != "BOOKED_OK"]
    st.subheader(f"Cash vs QuickBooks issues ({len(issues)})")
    st.plotly_chart(px.bar(issues.groupby("qb_status")["difference_aed"].agg(["count", "sum"]).reset_index(),
                           x="qb_status", y="count", hover_data=["sum"], title="Issues by type"), width="stretch")
    st.dataframe(issues, hide_index=True, width="stretch")

# ------------------------------------------------------------------ 6. model & governance
with tabs[5]:
    m = json.loads((MODELS / "metrics.json").read_text())
    st.subheader(f"This month ({month}): how the model performed")
    if len(exc):
        mix = exc["predicted_type"].value_counts()
        low_conf = int((exc["confidence"] < 0.6).sum())
        st.markdown(
            f"The model labeled **{len(exc)} exceptions**: " + ", ".join(f"{t} {mix.get(t, 0)}" for t in EXCEPTION_TYPES)
            + f". Average confidence **{exc['confidence'].mean():.0%}**; **{low_conf}** items under 60% confidence "
            f"and **{int(exc['needs_review'].sum())}** items in total went to a person for review.")
    key_file = KEY / f"{month}_answer_key.csv"
    log_file = RAW / month / "resolved_exceptions_log.csv"
    check_file, check_kind = (key_file, "test") if key_file.exists() else (
        (log_file, "training") if log_file.exists() else (None, None))
    if check_file is not None and len(exc):
        ak = pd.read_csv(check_file)[["txn_id", "resolution"]]
        e = exc.merge(ak, on="txn_id", how="left")
        lab = e.dropna(subset=["resolution"])
        acc = (lab["predicted_type"] == lab["resolution"]).mean() if len(lab) else 0
        led = res.ledger[res.ledger["is_prior"].eq(0)].set_index("txn_id")
        flagged = set(exc["txn_id"])
        key_of = (led["investor_token"] + "|" + led["expected_aed"].astype(str))
        flagged_keys = set(key_of[key_of.index.isin(flagged)])
        hidden = ak[~ak["txn_id"].isin(flagged) & ak["resolution"].isin(["POSSIBLE_ERROR", "DUPLICATE"])]
        # a duplicate counts as caught when its twin entry is flagged (either one gets reversed)
        hidden = hidden[~((hidden["resolution"] == "DUPLICATE") & hidden["txn_id"].map(key_of).isin(flagged_keys))]
        c = st.columns(3)
        c[0].metric("Model accuracy this month", f"{acc:.0%}")
        c[1].metric("Real errors/duplicates auto-matched by tolerances", len(hidden))
        c[2].metric("Flagged items that were actually fine", int(e["resolution"].isna().sum()))
        if check_kind == "test":
            st.caption(f"Checked against the answer key for {month}, a month the model never saw in training.")
        else:
            st.caption(f"{month} was one of the training months, so this accuracy is flattering. "
                       "The fair test is the unseen-month comparison below.")
        if len(hidden):
            st.warning("Loose tolerances can hide real errors as 'matched'. This is why tolerances are a "
                       "controlled setting (approved by the Head of Finance), not something the AI changes.")

    st.divider()
    st.subheader("Why XGBoost? One-time model selection test")
    st.caption(f"Fixed result: trained on {', '.join(m['train_months'])} and tested once on {m['test_month']}, "
               "a month the model never saw. This section does not change with the month you pick.")
    comp = pd.DataFrame([{"model": n, **v} for n, v in m["models"].items()])
    a, b = st.columns(2)
    a.plotly_chart(px.bar(comp.melt("model"), x="model", y="value", color="variable", barmode="group",
                          title=f"Accuracy and macro-F1 on {m['test_month']} ({m['test_rows']} exceptions)",
                          range_y=[0, 1]), width="stretch")
    cm = np.array(m["xgb_confusion"]["matrix"])
    b.plotly_chart(px.imshow(cm, x=EXCEPTION_TYPES, y=EXCEPTION_TYPES, text_auto=True,
                             labels=dict(x="Predicted", y="Actual"), title="XGBoost confusion matrix"),
                   width="stretch")
    st.markdown("""
| | Rules (IF-THEN) | Logistic regression | **XGBoost + SHAP (chosen)** |
|---|---|---|---|
| Accuracy on unseen month | {r:.0%} | {l:.0%} | **{x:.0%}** |
| Explain one decision to a CFO | Easiest: read the rule | Easy: weights | Good: top reasons for each item (SHAP) |
| Handles feature interactions (e.g. USD *and* round difference) | Only if someone writes the rule | No | Yes |
| Learns from new resolved exceptions | Manual rewrite | Retrain | Retrain |
""".format(r=m["models"]["Rules baseline"]["accuracy"], l=m["models"]["Logistic regression"]["accuracy"],
           x=m["models"]["XGBoost"]["accuracy"]))
    st.markdown("""**Limitations (stated plainly):**
- FEE vs FX on USD bank transfers is the weakest call (both are small shortfalls). Both lead to a small P&L entry, so the cost of confusing them is low, and both still show in the queue.
- Trained on ~450 resolved exceptions from 3 months. Accuracy should be re-checked monthly; the model is retrained as the team resolves new items.
- The model never posts entries or clears items on its own: it ranks and explains. High-risk, duplicates and material items always go to a person.
- Duplicates matter most on an investment platform: a duplicate ledger entry can mean investor units allocated twice.
""")
    st.plotly_chart(px.bar(pd.DataFrame(list(m["xgb_feature_importance"].items()), columns=["feature", "importance"])
                           .head(10).iloc[::-1].replace({"feature": FEATURE_LABELS}),
                           x="importance", y="feature", orientation="h", title="What the model relies on most"),
                    width="stretch")


# ------------------------------------------------------------------ 7. scale & ROI
with tabs[6]:
    st.subheader(f"This month ({month})")
    rate_exc = 100 * k["exceptions"] / k["ledger_txns"] if k["ledger_txns"] else 0
    st.markdown(
        f"**{k['ledger_txns']:,}** transactions reconciled in **{res.timings['total_s']:.1f} seconds**; "
        f"**{rate_exc:.0f}%** became exceptions and **{k.get('needs_review', 0)}** need a person. "
        f"At this speed, double the volume would take about **{2 * res.timings['total_s']:.1f} seconds**, "
        f"and about {2 * k.get('needs_review', 0)} items would need review.")
    st.divider()
    st.subheader("What happens if the data doubles? One-time benchmark (measured, not guessed)")
    st.caption("Fixed result: the same kind of month generated at 1x, 2x, 5x and 10x volume and timed once. "
               "It does not change with the month you pick.")
    bm = pd.DataFrame(json.loads((ROOT / "benchmarks" / "benchmarks.json").read_text()))
    a, b = st.columns([3, 2])
    a.dataframe(bm.rename(columns={"volume": "Volume", "ledger_rows": "Ledger rows", "cash_rows": "Cash rows",
                                   "exceptions": "Exceptions", "auto_match_rate_pct": "Auto-match %",
                                   "clean_s": "Clean (s)", "match_s": "Match (s)", "classify_s": "Classify (s)",
                                   "total_s": "Total (s)", "peak_memory_mb": "Peak memory (MB)",
                                   "unexplained_aed": "Unexplained (AED)"}), hide_index=True, width="stretch")
    b.plotly_chart(px.line(bm, x="ledger_rows", y=["total_s", "match_s"], markers=True,
                           title="Run time vs volume (seconds)"), width="stretch")
    st.markdown("""
- **2x volume:** run time roughly doubles (linear), still under 2 seconds. Nothing breaks.
- **What breaks first (around 10x):** memory. Matching pass 3 (amount + date) compares every open ledger line with every open cash line, so memory grows faster than volume (~1.1 GB at 10x), and Streamlit's free cloud tier allows about 1 GB.
- **Fix when needed:** compare only within date and amount buckets, store history in a database (DuckDB or Postgres), run the pipeline as a scheduled nightly job, and keep the app for review only.
- **Human side:** exceptions grow in proportion to volume (about 14% of transactions in the benchmark), so the risk-based queue matters more than speed: the team reviews only flagged items.
""")
    st.subheader(f"ROI calculator for {month} (change the assumptions)")
    st.caption(f"Uses {month}'s numbers: {k['exceptions']} exceptions, of which {k.get('needs_review', 0)} need review.")
    a, b, c, dcol = st.columns(4)
    manual_base = a.number_input("Manual hours per month today (actual)", 10, 300, 60, 5,
                                 help="Head of Finance's actual time on this reconciliation today.")
    vol = b.slider("Volume multiplier", 1.0, 10.0, 1.0, 0.5)
    min_exc_ai = c.slider("Minutes per flagged item with AI triage", 1, 30, 5, 1)
    rate = dcol.slider("Loaded cost per hour (AED)", 100, 600, 250, 25)
    n_exc = k["exceptions"] * vol
    n_review = k.get("needs_review", 0) * vol
    manual_h = manual_base * vol          # manual effort grows with volume
    ai_h = (n_review * min_exc_ai + (n_exc - n_review) * 1) / 60 + 1  # 1 min per auto-explained item + 1h run/sign-off
    c = st.columns(4)
    c[0].metric("Manual hours / month", f"{manual_h:,.0f}")
    c[1].metric("With this tool", f"{ai_h:,.1f}")
    c[2].metric("Hours saved / month", f"{manual_h - ai_h:,.0f}")
    c[3].metric("Value saved / year", aed((manual_h - ai_h) * rate * 12))

# ------------------------------------------------------------------ 8. agents
with tabs[7]:
    st.subheader(f"Multi-agent review of {month}: Analyst → Skeptic → CFO")
    brief = {
        "month": month, "kpis": {kk: (float(v) if isinstance(v, (np.floating, float)) else v) for kk, v in k.items()},
        "tolerances": {kk: v for kk, v in cfg.to_dict().items()},
        "exceptions_by_type": exc["predicted_type"].value_counts().to_dict() if len(exc) else {},
        "top_review_items": exc[exc["needs_review"]].nlargest(5, "risk_score")[
            ["txn_id", "investor_token", "predicted_type", "risk_score", "impact_aed"]].to_dict("records")
        if len(exc) else [],
    }
    brief["impact_by_type_aed"] = exc.groupby("predicted_type")["impact_aed"].sum().round(0).to_dict() if len(exc) else {}
    brief["cash_only"] = res.cash["status"].value_counts().reindex(
        ["UNIDENTIFIED_RECEIPT", "UNIDENTIFIED_PAYMENT", "BANK_CHARGE", "PRIOR_MONTH_TIMING_CLEARED"]).fillna(0).astype(int).to_dict()
    brief["quickbooks_issues"] = res.qb[res.qb["qb_status"] != "BOOKED_OK"].groupby("qb_status")["difference_aed"].agg(
        ["count", "sum"]).round(0).to_dict("index")
    brief["tieout_ledger_vs_cash"] = res.tieout_cash.to_dict("records")
    brief["tieout_cash_vs_qb"] = res.tieout_qb.to_dict("records")
    tool_h = (k.get("needs_review", 0) * min_exc_ai + (k["exceptions"] - k.get("needs_review", 0))) / 60 + 1
    brief["roi_estimate"] = {"manual_hours_month": manual_base, "tool_hours_month": round(tool_h, 1),
                             "hours_saved_month": round(manual_base - tool_h, 1), "cost_per_hour_aed": rate}
    api_key = _secret("ANTHROPIC_API_KEY")
    run_key = f"{month}|{cfg_items}"
    st.session_state.setdefault("agent_runs", {})
    memo = ROOT / "docs" / "agent_debate.md"
    saved_text = memo.read_text() if memo.exists() else ""
    saved = [s.strip() for s in saved_text.split("#### ") if s.strip()]
    is_saved_case = month == "2026-11" and cfg == ReconConfig()
    live = st.session_state.agent_runs.get(run_key)
    runs_used = st.session_state.get("agent_runs_used", 0)

    run_clicked = False
    if api_key:
        left, right = st.columns([3, 1])
        left.caption("The three agents work in turn on this month's masked numbers: the Analyst summarizes, the "
                     "Skeptic challenges, the CFO decides. A live run takes about 30–60 seconds.")
        run_clicked = right.button(f"▶ Run the agents on {month}", type="primary", width="stretch",
                                   disabled=runs_used >= AGENT_RUN_LIMIT)
        if runs_used >= AGENT_RUN_LIMIT:
            right.caption(f"Limit of {AGENT_RUN_LIMIT} runs per visit reached.")

    note = st.empty()
    cols = st.columns(3)
    if run_clicked:
        st.session_state.agent_runs_used = runs_used + 1
        outputs = []
        data_msg = "MASKED JSON:\n" + json.dumps(brief, default=str)
        for i, (title, sysprompt) in enumerate(AGENT_SPECS):
            with cols[i].container(border=True, height="stretch"):
                st.markdown(f"**{title}**")
                holder = st.empty()
                user = data_msg
                if i >= 1:
                    user += "\n\nANALYST'S ASSESSMENT:\n" + outputs[0]
                if i == 2:
                    user += "\n\nSKEPTIC'S CRITIQUE:\n" + outputs[1]
                try:
                    text = _render_stream(_claude_stream(api_key, sysprompt, [{"role": "user", "content": user}], 1500),
                                          holder, f"{title.split(':')[0][2:]} is working… usually 10–20 seconds")
                    if not text:
                        text = "No answer came back. Please click Run again."
                        holder.warning(text)
                except Exception as err:
                    text = _friendly_error(err)
                    holder.error(text)
                outputs.append(text)
        st.session_state.agent_runs[run_key] = outputs
        live = outputs
    elif live:
        for col, (title, _), body in zip(cols, AGENT_SPECS, live):
            with col.container(border=True, height="stretch"):
                st.markdown(f"**{title}**")
                st.markdown(body)
    elif is_saved_case and saved:
        note.caption("Showing the saved review for November 2026 at the standard settings."
                     + (" Click Run to redo it live." if api_key else ""))
        for col, sec in zip(cols, saved):
            title, _, body = sec.partition("\n")
            with col.container(border=True, height="stretch"):
                st.markdown(f"**{title.strip()}**")
                st.markdown(body.strip())
    else:
        note.info(f"No agent review yet for {month} with these settings. The saved review covers November 2026 at the "
                "standard settings only. " + (f"Click **Run the agents on {month}** to have them review these numbers."
                                              if api_key else "Live runs need the app owner's AI key."))
    if live:
        agent_text = "\n\n".join(f"{t}\n{b}" for (t, _), b in zip(AGENT_SPECS, live))
    elif is_saved_case:
        agent_text = saved_text
    else:
        agent_text = "No agent review has been run for this month yet."
    with st.expander("What the AI sees: the masked data summary (no names, emails or IBANs)"):
        st.json(brief, expanded=False)

    # ---------------------------------------------------------------- Q&A with the AI
    st.divider()
    st.subheader("Ask the AI about this month")
    st.caption(f"Answers come only from {month}'s masked summary, the model results and the agent review. "
               f"No investor names or raw files are sent. Limit: {QA_LIMIT} questions per visit. "
               "If something isn't in the data, the AI will say so.")
    if not api_key:
        st.info("Q&A is switched off: the app owner has not added an AI API key yet "
                "(Streamlit app → Settings → Secrets → ANTHROPIC_API_KEY).")
    else:
        context = json.dumps({
            "this_month_masked_brief": brief,
            "model_test_results": json.loads((MODELS / "metrics.json").read_text()),
            "scalability_benchmarks": json.loads((ROOT / "benchmarks" / "benchmarks.json").read_text()),
        }, default=str)
        system = (
            "You are the finance AI assistant inside an investor cash reconciliation app for a regulated digital "
            "investment platform. All data is synthetic and masked. Answer questions about the selected month's "
            "reconciliation, the exceptions, the model, the controls, scalability and ROI, using ONLY the JSON "
            "context and the agent review below. Never invent numbers, names or investors, and never try to "
            "identify a real person or company. If the question cannot be answered from the context, reply with "
            "the sentence 'That isn't in this app's data.' followed by one sentence suggesting two related questions "
            "you can answer. Decline questions unrelated to this app in one sentence. Answer directly, at most 150 "
            "words, plain English, AED amounts like AED2.45M. Investor references are masked tokens such as "
            "INV-1A2B3C4D.\n\n"
            f"CONTEXT JSON:\n{context}\n\nAGENT REVIEW (Analyst, Skeptic, CFO):\n{agent_text}")
        st.session_state.setdefault("qa", [])
        chat_area = st.container()  # conversation shows above the question box, like a normal chat
        with chat_area:
            for msg in st.session_state.qa:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
        examples = ["Why is FEE the weakest category?", "Which items should I review first?",
                    "What happens if the data volume doubles?", "Why should a CFO trust XGBoost here?"]
        cols = st.columns(len(examples))
        clicked = next((q for c_, q in zip(cols, examples) if c_.button(q, width="stretch")), None)
        typed = st.chat_input("Ask about the exceptions, controls, model or ROI…", max_chars=400)
        question = typed or clicked
        asked = sum(1 for msg in st.session_state.qa if msg["role"] == "user")
        if question and asked >= QA_LIMIT:
            chat_area.warning(f"Question limit reached for this visit ({QA_LIMIT}). Reload the page to start again.")
        elif question:
            st.session_state.qa.append({"role": "user", "content": question})
            with chat_area.chat_message("user"):
                st.markdown(question)
            with chat_area.chat_message("assistant"):
                holder = st.empty()
                try:
                    recent = st.session_state.qa[-8:]
                    while recent and recent[0]["role"] != "user":  # the API needs the first message from the user
                        recent = recent[1:]
                    answer = _render_stream(_claude_stream(api_key, system, recent), holder,
                                            "Thinking… answers usually take 5–15 seconds")
                    if not answer:
                        answer = NOT_IN_DATA
                        holder.info(answer)
                except Exception as err:  # network, key or credit problems: say so plainly
                    answer = _friendly_error(err)
                    holder.error(answer)
            st.session_state.qa.append({"role": "assistant", "content": answer})
