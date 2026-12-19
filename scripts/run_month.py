"""
Run the reconciliation for a month from the command line (no code changes needed).

    python scripts/run_month.py              # latest month folder in data/raw
    python scripts/run_month.py 2026-12      # a specific month
Writes the exception queue, tie-outs, cleaning log and quarantine to outputs/<month>/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recon.model import ExceptionClassifier  # noqa: E402
from recon.pipeline import ReconPipeline, discover_months  # noqa: E402

month = sys.argv[1] if len(sys.argv) > 1 else discover_months("data/raw")[-1]
pipe = ReconPipeline(classifier=ExceptionClassifier.load("models"))
res = pipe.run(month)
out = pipe.export(res)
print(f"{month}: {res.kpis['ledger_txns']:,} transactions, {res.kpis['auto_match_rate']}% auto-matched, "
      f"{res.kpis['exceptions']} exceptions ({res.kpis['needs_review']} need review), "
      f"unexplained AED {res.kpis['unexplained_leg1']:.2f} / {res.kpis['unexplained_leg2']:.2f}, "
      f"{res.timings['total_s']:.1f}s -> {out}")
