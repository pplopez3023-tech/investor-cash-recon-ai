"""
Scalability test: what happens when volume doubles (and beyond)?
Generates the same kind of month at 1x, 2x, 5x and 10x volume and times every stage.

Usage: python scripts/benchmark_scale.py
"""
import json
import resource
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_data import generate  # noqa: E402
from recon.model import ExceptionClassifier  # noqa: E402
from recon.pipeline import ReconPipeline  # noqa: E402

TMP = Path("/tmp/recon_scale")
OUT = Path("benchmarks")


def main(scales=(1, 2, 5, 10)):
    clf = ExceptionClassifier.load("models")
    rows = []
    for s in scales:
        d = TMP / f"x{s}"
        shutil.rmtree(d, ignore_errors=True)
        generate(["2026-10", "2026-11"], d, scale=s, seed=11, test_months=["2026-11"])
        pipe = ReconPipeline(classifier=clf)
        t0 = time.perf_counter()
        res = pipe.run("2026-11", raw_dir=d / "raw")
        wall = time.perf_counter() - t0
        rows.append({
            "volume": f"{s}x", "ledger_rows": res.kpis["ledger_txns"], "cash_rows": res.kpis["cash_lines"],
            "exceptions": res.kpis["exceptions"], "auto_match_rate_pct": float(res.kpis["auto_match_rate"]),
            "clean_s": round(res.timings["clean_s"], 2), "match_s": round(res.timings["match_s"], 2),
            "classify_s": round(res.timings["features_classify_s"], 2), "total_s": round(wall, 2),
            "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0),
            "unexplained_aed": res.kpis["unexplained_leg1"],
        })
        print(rows[-1])
    OUT.mkdir(exist_ok=True)
    (OUT / "benchmarks.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
