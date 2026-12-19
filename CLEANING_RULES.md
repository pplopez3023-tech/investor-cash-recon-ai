# Data Cleaning Rules (written before the code)

**Purpose:** turn three messy monthly exports (platform ledger, cash statements, QuickBooks GL) into clean, typed tables that can be reconciled.
**Owner:** Head of Finance. **Implemented in:** `recon/cleaning.py` (`DataCleaner`).

## Guiding principles

1. **Never guess money.** If an amount, date or currency is blank or unreadable and cannot be derived *with certainty*, the row goes to **quarantine** with a reason. It is never silently dropped or filled with an average.
2. **Fix only what is certain.** Spacing, letter case, known synonyms and number formats are safe to fix. Business meaning is not changed.
3. **Log everything.** Every rule records how many rows it touched, with a before/after example, so a reviewer or auditor can trace each change.
4. **Clean first, then mask, then match.** Personal data (names, emails, IBANs) is replaced by tokens right after cleaning, before matching or any AI prompt.

## Step-by-step reasoning

### Step 1: Repeated rows
| What we see | Why it happens | Rule |
|---|---|---|
| The same row appears twice with identical values | Export run twice / file appended | Remove the exact repeat, keep the first, count it |
| Same `txn_id` but *different* values | A real conflict between two versions of a record | Do not pick one. **Quarantine both versions after the first** |

*Important distinction:* a **business duplicate** (two different `txn_id`s for one payment) is *not* removed here. It is a reconciliation exception (`DUPLICATE`), because it may mean investor units were allocated twice. Cleaning removes only technical repeats.

### Step 2: Dates
| What we see | Rule |
|---|---|
| `2026-11-03`, `2026/11/03`, `03-Nov-2026`, `2026-11-03 14:22:00` | Unambiguous: parse with an explicit format list |
| `03/11/2026` | UAE convention is **day first** (DD/MM/YYYY): 3 Nov 2026 |
| `11/07/2026` in the November file | Day-first gives 11 July (wrong month); month-first gives 7 Nov (right month). One system exports US format, so use the reading that falls **inside the file's month** and log it as "US-format corrected" |
| Blank or unreadable date | **Quarantine.** A date drives the settlement window and month-end cut-off, so it cannot be guessed |

### Step 3: Amounts
| What we see | Rule |
|---|---|
| `AED 51,000.00`, `18,830.82`, ` 1250 ` | Remove currency text, commas and spaces, then convert to a number |
| `(1,250.00)` | Accounting brackets mean **negative** |
| Negative amount in the platform ledger | Direction comes from `txn_type` (subscription in, redemption/distribution out), so store the absolute value and log it |
| Blank or unreadable amount | **Quarantine.** No amount, nothing to reconcile |

### Step 4: Text and category fields (text errors)
| Field | Examples seen | Rule |
|---|---|---|
| `txn_type` | `subscription`, `SUBSCRIPTN`, `Sub`, `Redeem`, `DISTRIBUTON` | Trim, upper-case, map known synonyms, then fuzzy-match to the three valid values (score ≥ 70). Anything still unknown → quarantine |
| `currency` | `aed`, `Dhs`, `dirham`, `US$`, `USD Coin` | Map to `AED` / `USD` / `USDC` |
| `payment_rail` | `Bank Transfer`, `Credit Card`, `Crypto-USDC` | Map to `BANK` / `CARD` / `USDC` |
| `reference` | ` rwa-sub-2611-000019 ` | Trim, upper-case, remove spaces |
| `description` (bank) | mixed case | Upper-case so references can be read reliably |
| Names | `  AHMED KHAN`, `Ahmed Khan` | Trim, collapse spaces; the masking step normalizes case and "AL-"/"AL " |

### Step 5: Blanks (nulls): fill only when the answer is certain
| Blank field | Can we derive it safely? | Rule |
|---|---|---|
| Ledger `currency` on the **USDC** rail | Yes: the rail fixes the currency | Set to `USDC`, log it |
| Ledger `currency` on **bank/card** rail | No: could be AED or USD, a 3.67x difference | **Quarantine** |
| Cash `currency` | Yes: each account has one currency (bank and PSP in AED, custody wallet in USDC) | Set from the account, log it |
| Ledger `reference` | Not needed to proceed | Keep as `NO-REF`; matching falls back to investor + amount + date |
| Counterparty name / IBAN | Not needed to proceed | Keep blank; matching uses reference and amount |

### Step 6: Checks after cleaning
Duplicate IDs, dates outside the month and zero amounts are checked again on the **clean** data and shown in the app's *Data cleaning* tab. Anything still odd is flagged, never hidden.

## What "clean" means (output contract)
- One row per record, unique IDs
- `txn_date` / `value_date` are real dates; amounts are numbers (floats)
- Categories only take their valid values
- Every change is in the cleaning log; every rejected row is in quarantine with a reason
