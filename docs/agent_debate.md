### November 2026: agent review (default settings)

**🧮 Agent A: Analyst**
- 1,084 ledger transactions; **930 auto-matched (85.8%)**; 154 exceptions, of which **116 auto-explained** and **38 need review** (AED0.77M).
- Both tie-outs reconcile to **AED0.00 unexplained** (ledger ↔ cash, cash ↔ QuickBooks).
- Exceptions: Timing 75 · FX 31 · Possible error 18 · Fee 16 · Duplicate 14.
- Biggest themes: (1) **14 duplicate ledger entries, AED0.46M exposure**: risk of units allocated twice; (2) **39 unidentified receipts/payments, AED0.43M**: money in with no investor match; (3) **25 cash lines not booked in QuickBooks, AED0.34M**: GL is understated.
- The model is **86% accurate on an unseen month vs 77% for a rules-based approach**. Recommend it replaces manual matching.

**🔍 Agent B: Skeptic**
- *"Replace" is premature.* 86% on 146 test items is one month of evidence. FEE is only right half the time.
- *Tolerances can hide errors.* At default settings, **2 real errors were auto-matched** by the amount + date pass. Who approves tolerance changes, and is the change logged?
- *Duplicates are a holdings-control issue, not just accounting.* Is unit allocation blocked until a duplicate is cleared?
- *Unidentified receipts (AED0.43M) are client money.* They need an owner and an ageing limit, not just a list.
- *Privacy:* confirm that only the masked brief reaches any AI model, and that the salt is held outside the code.
- *Scale:* doubling is fine (1.3s), but 10x needs about 1.1 GB of memory, which is above the free cloud tier.
- **Conditions:** parallel run for 2 closes; strict mode at month end; allocation hold on duplicates and errors.

**🧭 Agent C: CFO decision**
**Approve with conditions: a pilot in parallel with the manual reconciliation for the Dec 2026 and Jan 2027 closes.**
- **Accepted:** month-end runs in **strict mode** (amount + date pass OFF: 0 hidden errors, at the cost of more items to review). Tolerances changed only by the Head of Finance, and logged.
- **Accepted:** unit allocation is held for all predicted DUPLICATE and POSSIBLE_ERROR items until a person clears them.
- **Accepted:** unidentified receipts get an owner and a 5-business-day ageing limit. Process fix: make the payment reference mandatory on the investor deposit screen.
- **Rejected:** retiring the manual process now. That decision comes after two clean parallel closes.
- **This month's actions:** book the 25 missing QuickBooks entries (AED0.34M); reverse the confirmed duplicates; chase the 18 possible errors.
- **Success metric:** model accuracy ≥ 80% on each month's resolved items, 0 unexplained in both tie-outs, review queue ≤ 50 items. **Stop trigger:** accuracy < 75%, or any unexplained difference.
- **ROI (actual manual effort today: about 60 hours a month):** about **60 hours → 6 hours a month**, about 54 hours saved, about AED0.16M a year at AED250/hour.
