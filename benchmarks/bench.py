"""Policy benchmark (PRD 01): mixed 80:20 short/long workload, 3 offered loads, seeds 1-5.

Results are simulated ticks, not GPU time. Writes benchmarks/results/latest.json and .csv.
Usage: python benchmarks/bench.py [--quick]
"""
import argparse
import csv
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from infsched import Config, Scheduler  # noqa: E402
from infsched.metrics import summarize  # noqa: E402
from infsched.trace import generate, parse_trace  # noqa: E402

OUT = Path(__file__).parent / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="300 requests, seeds 1-2")
    args = ap.parse_args()
    n, seeds = (300, [1, 2]) if args.quick else (1000, [1, 2, 3, 4, 5])
    loads = {"low": 0.08, "medium": 0.16, "high": 0.30}  # requests per tick
    base = dict(max_sequences=16, token_budget=512, block_size=16, num_blocks=1024, prefill_chunk=128)
    rows, t0 = [], time.perf_counter()
    for load, rate in loads.items():
        for seed in seeds:
            reqs, cancels = parse_trace(generate(n=n, seed=seed, rate=rate))
            for pol in ("static", "continuous", "chunked"):
                w = time.perf_counter()
                s = Scheduler(Config(policy=pol, **base))
                s.run(reqs, cancels)
                m = summarize(s)
                rows.append({"load": load, "rate": rate, "seed": seed, "policy": pol,
                             "makespan": m["makespan_ticks"], "throughput": m["throughput_tokens_per_tick"],
                             "ttft_p50": m["ttft_p50"], "ttft_p95": m["ttft_p95"], "itl_p95": m["itl_p95"],
                             "peak_blocks": m["peak_blocks"], "max_wait": m["max_wait"],
                             "sim_wall_s": round(time.perf_counter() - w, 3)})
    agg = {}
    for r in rows:
        agg.setdefault((r["load"], r["policy"]), []).append(r)
    summary = [{"load": l, "policy": p, **{k: round(statistics.mean(x[k] for x in v), 2)
                                           for k in ("makespan", "throughput", "ttft_p95", "itl_p95")}}
               for (l, p), v in agg.items()]
    targets = []
    for load in loads:
        st = next(s for s in summary if s["load"] == load and s["policy"] == "static")
        best = min((s for s in summary if s["load"] == load and s["policy"] != "static"),
                   key=lambda s: s["makespan"])
        ok = best["makespan"] <= 0.9 * st["makespan"] or (
            best["ttft_p95"] < st["ttft_p95"] and best["throughput"] >= 0.95 * st["throughput"])
        targets.append({"name": f"{load} load: >=10% shorter makespan or better TTFT vs static",
                        "target": "hypothesis", "actual": f"{best['policy']} makespan {best['makespan']} vs "
                        f"static {st['makespan']}; ttft_p95 {best['ttft_p95']} vs {st['ttft_p95']}", "met": ok})
    hi = {s["policy"]: s for s in summary if s["load"] == "high"}
    result = {
        "project": "01", "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "quick" if args.quick else "full", "python": platform.python_version(),
        "platform": platform.platform(), "params": {"n": n, "seeds": seeds, "loads": loads, **base},
        "headline": {f"high_makespan_{p}": hi[p]["makespan"] for p in hi}
        | {f"high_ttft_p95_{p}": hi[p]["ttft_p95"] for p in hi},
        "targets": targets, "summary": summary, "rows": rows,
        "runtime_s": round(time.perf_counter() - t0, 2),
        "notes": "Units are simulated ticks/token-cost units; wall-clock only measures simulator overhead.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latest.json").write_text(json.dumps(result, indent=1))
    with open(OUT / "latest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in summary:
        print(s)
    for t in targets:
        print(("MET  " if t["met"] else "MISS ") + t["name"] + " :: " + t["actual"])


if __name__ == "__main__":
    main()
