"""
Generate SYNTHETIC reconciliation data for an investment platform.

Nothing here is real. Names, emails and IBANs are made up so the pipeline can
show how personal data is masked before any analysis or AI prompt.

For each month it writes three "system exports" to data/raw/<YYYY-MM>/:
    platform_ledger.csv   - what the investment platform recorded
    cash_statements.csv   - bank (AED), card PSP settlements and USDC custody wallet
    quickbooks_gl.csv     - what was booked to the cash accounts in QuickBooks

It also writes the "resolved exceptions log" a finance team would keep:
    data/raw/<YYYY-MM>/resolved_exceptions_log.csv   (training months only)
    data/answer_key/<YYYY-MM>_answer_key.csv          (test month, hidden from training)

Usage:
    python scripts/generate_data.py                 # Aug-Nov 2026, normal volume
    python scripts/generate_data.py --scale 2 --months 2026-12 --out data/scale_test
"""
import argparse
import calendar
import string
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PEG = 3.6725  # AED per USD (and per USDC)

FIRST = ["Ahmed", "Fatima", "Omar", "Aisha", "Rahul", "Priya", "Maria", "Jose", "Wei", "Li",
         "James", "Sarah", "Mohammed", "Noura", "Arjun", "Ananya", "Paolo", "Grace", "Hassan",
         "Layla", "Daniel", "Emma", "Khalid", "Mariam", "Vikram", "Sofia", "Chen", "Mei",
         "Yusuf", "Hana", "Lucas", "Olivia", "Tariq", "Rania", "Kiran", "Isabel", "Ivan", "Elena"]
LAST = ["Al Mansoori", "Al Hashimi", "Khan", "Sharma", "Reyes", "Santos", "Wang", "Zhang",
        "Smith", "Brown", "Al Suwaidi", "Haddad", "Patel", "Iyer", "Cruz", "Garcia", "Nasser",
        "Rahman", "Fernandes", "Ong", "Petrov", "Rossi", "Kapoor", "Mendoza", "Tan", "Lee",
        "Al Falasi", "Ibrahim", "Costa", "Novak"]
ASSETS = ["AST-RE-DXB-MARINA01", "AST-RE-DXB-JVC02", "AST-RE-AUH-SAADIYAT03",
          "AST-PC-FUND04", "AST-GOLD-05", "AST-ART-06", "AST-RE-RAK-07"]


def month_range(start: str, end: str):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


def make_investors(rng, n=650):
    rows = []
    used = set()
    while len(rows) < n:
        f, l = rng.choice(FIRST), rng.choice(LAST)
        name = f"{f} {l}"
        if name in used:
            name = f"{f} {rng.choice(list(string.ascii_uppercase))}. {l}"
            if name in used:
                continue
        used.add(name)
        iban = "AE" + "".join(rng.choice(list("0123456789"), 21))
        rows.append({
            "name": name,
            "email": f"{f.lower()}.{l.lower().replace(' ', '')}{rng.integers(1, 99)}@example.com",
            "iban": iban,
            "pref_ccy": rng.choice(["AED", "USD"], p=[0.5, 0.5]),
        })
    return pd.DataFrame(rows)


def mangle_ref(rng, ref):
    """Investors often type the payment reference wrongly or leave it out."""
    r = rng.random()
    if r < 0.45:
        return None                      # no reference
    chars = list(ref)
    i = rng.integers(len(ref) - 6, len(ref))
    if r < 0.75:
        chars[i] = str(rng.integers(0, 10))  # typo in a digit
        return "".join(chars)
    return ref[:-2]                      # truncated


def name_variant(rng, name):
    parts = name.split(" ")
    if rng.random() < 0.5 and len(parts) >= 2:
        return f"{parts[0][0]}. {' '.join(parts[1:])}".upper()
    return name.upper().replace(" AL ", " AL-")


# ----------------------------------------------------------------------------
# Real system exports are messy. These functions add the kinds of errors finance
# teams actually see, so the cleaning stage has real work to do.
# ----------------------------------------------------------------------------
def _fmt_date(rng, iso):
    d = date.fromisoformat(iso)
    r = rng.random()
    if r < 0.06:
        return d.strftime("%d/%m/%Y")            # UAE day-first
    if r < 0.09:
        return d.strftime("%d-%b-%Y")            # 03-Nov-2026
    if r < 0.11:
        return d.strftime("%Y/%m/%d")
    if r < 0.13:
        return d.isoformat() + f" {rng.integers(0, 24):02d}:{rng.integers(0, 60):02d}:00"
    if r < 0.14:
        return d.strftime("%m/%d/%Y")            # a US-format export from one system
    return iso


def _fmt_amount(rng, x, negatives_in_brackets=False):
    r = rng.random()
    if r < 0.05:
        s = f"{abs(x):,.2f}"
        return f"({s})" if (x < 0 and negatives_in_brackets) else ("-" + s if x < 0 else s)
    if r < 0.08:
        return f"AED {x:,.2f}" if x >= 0 else f"-AED {abs(x):,.2f}"
    if r < 0.09:
        return f" {x} "
    return x


TYPE_TYPOS = {"SUBSCRIPTION": ["subscription", "Subscription ", "SUBSCRIPTN", "Sub"],
              "REDEMPTION": ["redemption", "Redeem", "REDEMPTION "],
              "DISTRIBUTION": ["distribution", "Dist", "DISTRIBUTON"]}
CCY_TYPOS = {"AED": ["aed", "Dhs", "AED ", "dirham"], "USD": ["usd", "US$", "USD "], "USDC": ["usdc", "USD Coin"]}
RAIL_TYPOS = {"BANK": ["Bank Transfer", "bank", "BANK "], "CARD": ["card", "Credit Card"], "USDC": ["Crypto-USDC", "usdc"]}


def dirty_ledger(rng, L):
    L = L.copy().astype(object)
    n = len(L)
    L["txn_date"] = [_fmt_date(rng, v) for v in L["txn_date"]]
    L["amount"] = [_fmt_amount(rng, float(v)) for v in L["amount"]]
    for col, typos in [("txn_type", TYPE_TYPOS), ("currency", CCY_TYPOS), ("payment_rail", RAIL_TYPOS)]:
        m = rng.random(n) < 0.06
        L.loc[m, col] = [rng.choice(typos[v]) for v in L.loc[m, col]]
    m = rng.random(n) < 0.04
    L.loc[m, "reference"] = [f" {v.lower()} " for v in L.loc[m, "reference"]]
    m = rng.random(n) < 0.03
    L.loc[m, "investor_name"] = [f"  {v.upper()}" for v in L.loc[m, "investor_name"]]
    # blanks
    for col, p in [("amount", 0.003), ("currency", 0.006), ("reference", 0.005), ("txn_date", 0.002)]:
        m = rng.random(n) < p
        L.loc[m, col] = None
    # exact repeated rows from a double export
    rep = L.sample(n=max(1, int(n * 0.01)), random_state=int(rng.integers(1e6)))
    return pd.concat([L, rep]).sort_index(kind="stable").reset_index(drop=True)


def dirty_cash(rng, C):
    C = C.copy().astype(object)
    n = len(C)
    C["value_date"] = [_fmt_date(rng, v) for v in C["value_date"]]
    C["amount"] = [_fmt_amount(rng, float(v), negatives_in_brackets=True) for v in C["amount"]]
    m = rng.random(n) < 0.05
    C.loc[m, "description"] = [f"  {str(v).lower()}  " for v in C.loc[m, "description"]]
    m = rng.random(n) < 0.04
    C.loc[m, "currency"] = [rng.choice(CCY_TYPOS[v]) for v in C.loc[m, "currency"]]
    m = rng.random(n) < 0.003
    C.loc[m, "amount"] = None
    rep = C.sample(n=max(1, int(n * 0.008)), random_state=int(rng.integers(1e6)))
    return pd.concat([C, rep]).sort_index(kind="stable").reset_index(drop=True)


def dirty_qb(rng, Q):
    Q = Q.copy().astype(object)
    Q["txn_date"] = [_fmt_date(rng, v) for v in Q["txn_date"]]
    Q["amount_aed"] = [_fmt_amount(rng, float(v), negatives_in_brackets=True) for v in Q["amount_aed"]]
    return Q


def generate(months, out_dir, scale=1.0, seed=7, test_months=None):
    rng = np.random.default_rng(seed)
    investors = make_investors(rng, int(650 * max(1, scale)))
    test_months = set(test_months or [])
    out_dir = Path(out_dir)

    ledger_rows, cash_rows, labels = [], [], []
    seq_global = 0

    for mon in months:
        y, m = map(int, mon.split("-"))
        days = calendar.monthrange(y, m)[1]
        yymm = f"{y % 100:02d}{m:02d}"
        n = int(rng.normal(1100, 40) * scale)
        seq = 0
        for _ in range(n):
            seq += 1
            seq_global += 1
            inv = investors.iloc[rng.integers(len(investors))]
            ttype = rng.choice(["SUBSCRIPTION", "REDEMPTION", "DISTRIBUTION"], p=[0.75, 0.13, 0.12])
            if ttype == "SUBSCRIPTION":
                rail = rng.choice(["BANK", "CARD", "USDC"], p=[0.55, 0.25, 0.20])
            else:
                rail = rng.choice(["BANK", "USDC"], p=[0.85, 0.15])
            if rail == "USDC":
                ccy = "USDC"
            elif rail == "CARD":
                ccy = rng.choice(["AED", "USD"], p=[0.6, 0.4])
            else:
                ccy = inv["pref_ccy"]

            # amount in AED terms, then into the transaction currency
            if ttype == "SUBSCRIPTION":
                aed = float(np.clip(rng.lognormal(np.log(22000), 0.9), 1000, 750000))
                if rail == "CARD":
                    aed = float(np.clip(rng.lognormal(np.log(5000), 0.8), 300, 36700))
            elif ttype == "REDEMPTION":
                aed = float(np.clip(rng.lognormal(np.log(40000), 0.8), 5000, 600000))
            else:
                aed = float(np.clip(rng.lognormal(np.log(700), 0.7), 50, 8000))
            amt = aed if ccy == "AED" else aed / PEG
            amt = round(amt / 100) * 100 if (rng.random() < 0.5 and ttype != "DISTRIBUTION" and rail != "CARD") else round(amt, 2)
            amt = max(amt, 50.0)

            # business-ish dates
            d = int(rng.integers(1, days + 1))
            tdate = date(y, m, d)
            code = {"SUBSCRIPTION": "SUB", "REDEMPTION": "RED", "DISTRIBUTION": "DST"}[ttype]
            ref = f"RWA-{code}-{yymm}-{seq:06d}"
            txn_id = f"PLT-{yymm}-{seq:06d}"
            sign = 1 if ttype == "SUBSCRIPTION" else -1

            # ---- scenario (ground truth) ----
            elig = {"TIMING": 0.035, "POSSIBLE_ERROR": 0.015, "DUPLICATE": 0.010}
            if rail == "BANK":
                elig["FEE"] = 0.045
                if ccy == "USD":
                    elig["FX"] = 0.11
            if rail == "CARD" and ccy == "USD":
                elig["FX"] = 0.04
            r = rng.random()
            label, acc = "MATCHED", 0.0
            for k, p in elig.items():
                acc += p
                if r < acc:
                    label = k
                    break

            ledger_amt = amt
            ledger_rows.append({
                "txn_id": txn_id, "txn_date": tdate.isoformat(), "txn_type": ttype,
                "investor_name": inv["name"], "investor_email": inv["email"], "investor_iban": inv["iban"],
                "asset_code": rng.choice(ASSETS), "currency": ccy, "amount": ledger_amt,
                "payment_rail": rail, "reference": ref, "status": "SETTLED", "_month": mon,
            })

            # ---- cash line ----
            lag = {"BANK": int(rng.integers(0, 3)), "CARD": int(rng.integers(1, 4)), "USDC": 0}[rail]
            cash_amt_ccy = amt
            make_cash = True
            err_kind = None
            if label == "TIMING":
                lag = int(rng.integers(6, 16))
                if rng.random() < 0.25:  # some genuinely just slow, mid-month
                    lag = int(rng.integers(4, 9))
            elif label == "POSSIBLE_ERROR":
                err_kind = rng.choice(["miskey", "not_received", "short_paid"], p=[0.45, 0.3, 0.25])
                if err_kind == "miskey":
                    s = f"{amt:.2f}".split(".")[0]
                    if len(s) >= 3 and s[-3] != s[-2]:
                        s2 = s[:-3] + s[-2] + s[-3] + s[-1]
                        ledger_rows[-1]["amount"] = float(s2)
                    else:
                        ledger_rows[-1]["amount"] = float(amt * 10)
                elif err_kind == "not_received":
                    make_cash = False
                else:
                    cash_amt_ccy = round(amt * rng.uniform(0.5, 0.92), 2)

            vdate = tdate + timedelta(days=lag)
            if label == "MATCHED" and make_cash and vdate.month != tdate.month:
                label = "TIMING"   # normal settlement lag that crosses month end is a timing item
            if rail == "BANK":
                source, acct_ccy = "BANK-AED-OPS", "AED"
                if ccy == "USD":
                    spread = rng.uniform(0.0, 0.0012) if label != "FX" else rng.uniform(0.004, 0.015)
                    cash_aed = cash_amt_ccy * PEG * (1 - spread)
                else:
                    cash_aed = cash_amt_ccy
                if label == "FEE":
                    cash_aed -= float(rng.choice([25, 35, 50, 52.5, 75, 90, 105, 150]))
                cash_val = round(cash_aed, 2)
            elif rail == "CARD":
                source, acct_ccy = "PSP-SETTLEMENT", "AED"
                if ccy == "USD":
                    spread = rng.uniform(-0.0008, 0.0008) if label != "FX" else rng.uniform(0.005, 0.02)
                    cash_val = round(cash_amt_ccy * PEG * (1 - spread), 2)
                else:
                    cash_val = round(cash_amt_ccy, 2)
            else:
                source, acct_ccy = "CUSTODY-USDC", "USDC"
                net_fee = round(rng.uniform(0.5, 2.5), 2) if sign < 0 else 0.0
                cash_val = round(cash_amt_ccy - net_fee, 2)

            cp_name = inv["name"].upper() if rng.random() < 0.85 else name_variant(rng, inv["name"])
            desc_ref = ref if rng.random() < 0.85 else mangle_ref(rng, ref)
            if rail == "BANK":
                desc = (f"{'INWARD TT' if sign > 0 else 'OUTWARD TT'} {desc_ref or ''} "
                        f"{'FROM' if sign > 0 else 'TO'} {cp_name}").replace("  ", " ")
            elif rail == "CARD":
                desc = f"CARD SETTLEMENT {desc_ref or 'ORDER ' + str(rng.integers(10**7, 10**8))}"
            else:
                desc = f"USDC {'IN' if sign > 0 else 'OUT'} {desc_ref or ''} 0x{rng.integers(16**8, 16**9):x}".replace("  ", " ")

            cash_rec = {
                "value_date": vdate.isoformat(), "source": source, "description": desc,
                "counterparty_name": cp_name if rail != "CARD" else "",
                "counterparty_iban": inv["iban"] if rail == "BANK" else "",
                "currency": acct_ccy, "amount": sign * cash_val, "_ref_true": ref,
            }
            if make_cash:
                cash_rows.append(cash_rec)
            labels.append({"txn_id": txn_id, "month": mon, "true_label": label,
                           "error_kind": err_kind or ""})

            if label == "DUPLICATE":
                # the platform recorded the same payment twice (retry / double click)
                seq += 1
                dup_id = f"PLT-{yymm}-{seq:06d}"
                dup_ref = ref if rng.random() < 0.5 else f"RWA-{code}-{yymm}-{seq:06d}"
                dup_date = tdate + timedelta(days=int(rng.integers(0, 2)))
                if dup_date.month != m:
                    dup_date = tdate
                ledger_rows.append({**ledger_rows[-1], "txn_id": dup_id, "reference": dup_ref,
                                    "txn_date": dup_date.isoformat(), "amount": amt})
                labels[-1]["true_label"] = "MATCHED"          # original pays out normally
                labels.append({"txn_id": dup_id, "month": mon, "true_label": "DUPLICATE", "error_kind": ""})

        # bank-only items: unidentified receipts and bank charges
        for _ in range(int(rng.integers(5, 12) * scale)):
            d = date(y, m, int(rng.integers(1, days + 1)))
            nm = f"{rng.choice(FIRST)} {rng.choice(LAST)}".upper()
            cash_rows.append({"value_date": d.isoformat(), "source": "BANK-AED-OPS",
                              "description": f"INWARD TT FROM {nm} INVESTMENT",
                              "counterparty_name": nm,
                              "counterparty_iban": "AE" + "".join(rng.choice(list("0123456789"), 21)),
                              "currency": "AED", "amount": float(round(rng.uniform(2000, 60000), -2)),
                              "_ref_true": ""})
        for txt, amt_c in [("ACCOUNT MAINTENANCE CHARGE", -150.0), ("SWIFT CHARGES MONTHLY", -420.0)]:
            cash_rows.append({"value_date": date(y, m, days).isoformat(), "source": "BANK-AED-OPS",
                              "description": txt, "counterparty_name": "", "counterparty_iban": "",
                              "currency": "AED", "amount": amt_c, "_ref_true": ""})

    ledger = pd.DataFrame(ledger_rows)
    cash = pd.DataFrame(cash_rows)
    lab = pd.DataFrame(labels)

    # statement ids and month split by VALUE date (late settlements land in next month's statement)
    cash["_vmonth"] = cash["value_date"].str[:7]
    cash = cash.sort_values(["value_date", "source"]).reset_index(drop=True)
    cash["stmt_id"] = [f"STMT-{v[2:4]}{v[5:7]}-{i:06d}" for i, v in enumerate(cash["value_date"], 1)]

    all_months = set(months)
    for mon in months:
        mdir = out_dir / "raw" / mon
        mdir.mkdir(parents=True, exist_ok=True)
        L = ledger[ledger["_month"] == mon].drop(columns=["_month"])
        C = cash[cash["_vmonth"] == mon].copy()
        dirty_ledger(rng, L).to_csv(mdir / "platform_ledger.csv", index=False)
        cash_cols = ["stmt_id", "value_date", "source", "description", "counterparty_name",
                     "counterparty_iban", "currency", "amount"]
        dirty_cash(rng, C[cash_cols]).to_csv(mdir / "cash_statements.csv", index=False)

        # QuickBooks: bank-feed postings to cash accounts, with some booking gaps
        acct = {"BANK-AED-OPS": "1010 Bank - AED Operating", "PSP-SETTLEMENT": "1015 PSP Clearing",
                "CUSTODY-USDC": "1020 USDC Custody (AED eq.)"}
        qb = []
        q = 0
        for _, row in C.iterrows():
            r = rng.random()
            if r < 0.025:
                continue  # never booked in QuickBooks
            aed = row["amount"] * (PEG if row["currency"] == "USDC" else 1)
            aed = round(aed, 2)
            if r < 0.031:
                s = f"{abs(aed):.2f}"
                i = s.index(".")
                if i >= 3 and s[i - 3] != s[i - 2]:
                    s = s[:i - 3] + s[i - 2] + s[i - 3] + s[i - 1:]
                    aed = float(s) * (1 if aed > 0 else -1)
            q += 1
            qb.append({"qb_txn_id": f"QB-{mon.replace('-', '')}-{q:05d}", "txn_date": row["value_date"],
                       "account": acct[row["source"]],
                       "memo": f"Bank feed {row['stmt_id']} {row['description'][:40]}",
                       "amount_aed": aed})
        for _ in range(int(rng.integers(2, 5))):  # manual entries hitting cash with no statement line
            q += 1
            d = date(int(mon[:4]), int(mon[5:]), int(rng.integers(1, 28)))
            qb.append({"qb_txn_id": f"QB-{mon.replace('-', '')}-{q:05d}", "txn_date": d.isoformat(),
                       "account": "1010 Bank - AED Operating", "memo": "Manual JE - reclass",
                       "amount_aed": float(round(rng.uniform(-8000, 8000), 2))})
        dirty_qb(rng, pd.DataFrame(qb)).to_csv(mdir / "quickbooks_gl.csv", index=False)

        labm = lab[lab["month"] == mon]
        exc = labm[labm["true_label"] != "MATCHED"][["txn_id", "true_label"]].copy()
        if mon in test_months:
            (out_dir / "answer_key").mkdir(parents=True, exist_ok=True)
            exc.rename(columns={"true_label": "resolution"}).to_csv(
                out_dir / "answer_key" / f"{mon}_answer_key.csv", index=False)
        else:
            # the human-resolved log: ~3% recorded under the wrong category (real-life noise)
            exc = exc.rename(columns={"true_label": "resolution"})
            flip = rng.random(len(exc)) < 0.03
            cats = ["TIMING", "FX", "FEE", "DUPLICATE", "POSSIBLE_ERROR"]
            exc.loc[flip, "resolution"] = rng.choice(cats, flip.sum())
            exc["resolved_by"] = "Finance"
            exc.to_csv(mdir / "resolved_exceptions_log.csv", index=False)

    print(f"Wrote {len(months)} month(s) to {out_dir}: {len(ledger):,} ledger rows, {len(cash):,} cash lines")
    print(lab[lab["true_label"] != "MATCHED"].groupby(["month", "true_label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-08")
    ap.add_argument("--end", default="2026-12")
    ap.add_argument("--test", nargs="+", default=["2026-11", "2026-12"], help="months kept unseen")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    generate(month_range(a.start, a.end), a.out, scale=a.scale, seed=a.seed, test_months=a.test)
