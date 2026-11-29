"""CLI: simulate | compare | gen-trace | demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .metrics import report, summarize, utilization_strip
from .models import POLICIES, Config, SchedulerError
from .scheduler import Scheduler
from .trace import demo_trace, generate, load_trace, parse_trace


def build_config(args, policy: str | None = None) -> Config:
    base = json.loads(Path(args.config).read_text()) if getattr(args, "config", None) else {}
    for key in ("max_sequences", "token_budget", "block_size", "num_blocks", "prefill_chunk",
                "aging_rate", "reserve"):
        val = getattr(args, key, None)
        if val is not None:
            base[key] = val
    base["policy"] = policy or args.policy
    return Config(**base)


def run_policy(trace: dict, cfg: Config) -> Scheduler:
    reqs, cancels = parse_trace(trace)
    sched = Scheduler(cfg)
    sched.run(reqs, cancels)
    return sched


def comparison_table(trace: dict, cfg_for) -> list[dict]:
    rows = []
    for pol in POLICIES:
        s = run_policy(trace, cfg_for(pol))
        rows.append(summarize(s) | {"strip": utilization_strip(s, 48)})
    return rows


def print_table(rows: list[dict]) -> None:
    cols = ["policy", "makespan_ticks", "throughput_tokens_per_tick", "ttft_p50", "ttft_p95",
            "itl_p95", "max_wait", "peak_blocks", "slot_utilization"]
    print("  ".join(f"{c[:14]:>14}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r[c]):>14}" for c in cols))


def cmd_demo(args) -> int:
    trace = demo_trace()
    def cfg(policy: str) -> Config:
        return Config(policy=policy, max_sequences=4, token_budget=256, block_size=16, num_blocks=256,
                      prefill_chunk=64)
    print("Demo trace: 1 long (1536-token prompt) + 3 short requests, 1 impossible, 1 canceled mid-decode")
    print("Config: 4 slots, 256 cost units/tick, 256 KV blocks x 16 tokens\n")
    rows = comparison_table(trace, cfg)
    print_table(rows)
    print("\nSlot utilization timeline (darker = more slots busy):")
    for r in rows:
        print(f"  {r['policy']:>10} |{r['strip']}|")
    s = run_policy(trace, cfg("continuous"))
    print("\nTerminal events (continuous):")
    for e in s.events:
        if e.kind in ("reject", "cancel", "complete"):
            print(f"  tick {e.tick:>4}  {e.id:<10} {e.kind:<9} {e.detail}")
    print("\nWhy: static admits a cohort and waits for it to drain, so short requests queue behind the\n"
          "long one. Continuous refills freed slots every tick, but prefill-first lets the long prompt take\n"
          "the whole budget, delaying short requests' first token. Chunked decodes first and gives each\n"
          "prompt a bounded chunk before spending leftovers, so short requests get their first token\n"
          "sooner at the cost of slightly slower long prefill. Memory admission is conservative: each\n"
          "request reserves prompt+max_new blocks up front, which can leave blocks idle but can never\n"
          "deadlock (--reserve dynamic trades that for recompute preemption).")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="infsched", description="Deterministic LLM inference scheduler")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def knobs(p):
        p.add_argument("--config")
        p.add_argument("--max-sequences", dest="max_sequences", type=int)
        p.add_argument("--token-budget", dest="token_budget", type=int)
        p.add_argument("--block-size", dest="block_size", type=int)
        p.add_argument("--num-blocks", dest="num_blocks", type=int)
        p.add_argument("--prefill-chunk", dest="prefill_chunk", type=int)
        p.add_argument("--aging-rate", dest="aging_rate", type=float)
        p.add_argument("--reserve", choices=["max", "dynamic"])
        p.add_argument("--seed", type=int, default=42)

    sim = sub.add_parser("simulate")
    sim.add_argument("--trace", required=True)
    sim.add_argument("--policy", choices=POLICIES, default="continuous")
    sim.add_argument("--out")
    knobs(sim)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("--trace", required=True)
    cmp_.add_argument("--policy", default="continuous")
    knobs(cmp_)
    gen = sub.add_parser("gen-trace")
    gen.add_argument("--n", type=int, default=1000)
    gen.add_argument("--rate", type=float, default=0.25)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--out", required=True)
    sub.add_parser("demo")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "demo":
            return cmd_demo(args)
        if args.cmd == "gen-trace":
            Path(args.out).write_text(json.dumps(generate(args.n, args.seed, args.rate), indent=1))
            print(f"wrote {args.n} requests to {args.out}")
            return 0
        trace = json.loads(Path(args.trace).read_text())
        load_trace(args.trace)  # validate early
        if args.cmd == "compare":
            print_table(comparison_table(trace, lambda p: build_config(args, p)))
            return 0
        s = run_policy(trace, build_config(args))
        rep = report(s) | {"seed": args.seed, "trace": args.trace}
        if args.out:
            Path(args.out).write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep["summary"], indent=1))
        return 0
    except SchedulerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
