<!-- standalone:begin -->
# Batchwise

**LLM inference scheduler simulator: static vs continuous vs chunked-prefill batching.**

[![ci](https://github.com/ravirs/batchwise/actions/workflows/ci.yml/badge.svg)](https://github.com/ravirs/batchwise/actions/workflows/ci.yml) [![page](https://img.shields.io/badge/page-batchwise-2a78d6)](https://ravirs.github.io/batchwise/) [![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Model servers must share limited decode capacity among requests with different arrival times, prompt and output lengths. Static batches waste slots and short requests wait behind long prefills. This simulator makes the latency / throughput / fairness / memory-admission trade-off measurable without a GPU.

**Highlights**

- Continuous batching cut makespan from 2,560 to 1,123 ticks at high load versus static cohorts; chunked prefill cut p95 time-to-first-token from 18.5 to 8 ticks at the same throughput.
- A dynamic-reservation mode livelocked (the same request was preempted and re-admitted every tick) until admission was frozen after a memory stall - a nice example of why vLLM-style schedulers prioritise preempted work.
- Every tick asserts capacity invariants (token budget, active sequences, block ownership), so any policy bug fails loudly instead of skewing results.

Project page: https://ravirs.github.io/batchwise/ · by [Ravindra Sawant](https://www.linkedin.com/in/ravindra-sawant-7164193/) · [all my work](https://ravirs.github.io/)
<!-- standalone:end -->

## Overview
Deterministic, GPU-free simulator for comparing LLM serving schedulers: **FCFS static batching**, **continuous
batching** and **chunked prefill with aging**, all with KV-block memory admission. Built to a four-page product spec (requirements below).

## Quickstart
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m infsched demo                       # one-command demo
PYTHONPATH=src python -m infsched simulate --trace examples/mixed.json --policy continuous --seed 42 --out report.json
PYTHONPATH=src python -m infsched compare --trace examples/mixed.json --config examples/config.json
python -m pytest -q                                          # acceptance tests T01–T05
python benchmarks/bench.py --quick                           # policy benchmark → benchmarks/results/latest.json
```
Dependencies: standard library only (pytest for tests). Seeds are explicit; identical traces replay identically.

## Requirement status
| Req | Pri | Status | Evidence |
|---|---|---|---|
| FR-01 request intake + statuses | P0 | ✅ pass | T01, T03 |
| FR-02 static + continuous behind one policy interface | P0 | ✅ pass | T02, T04 |
| FR-03 KV block charging, queueing, infeasible rejection | P0 | ✅ pass | T03, T04 |
| FR-04 event log + TTFT/ITL/E2E/queue/utilization metrics | P0 | ✅ pass | T01, T04 |
| FR-05 chunked prefill, aging, cancellation, comparison | P1 | ✅ pass | T05, T03, `compare` |
| Dynamic reservation + recompute preemption (extension) | P1 | ✅ pass | `test_dynamic_mode_*` |

## Design
See [docs/architecture.md](docs/architecture.md). Key choices: integer ticks with a fixed token-cost allowance;
strict policy-order admission (head-of-line blocking instead of starvation); first token = first decode completion;
`reserve=max` makes deadlock impossible by construction.

## Benchmark
`benchmarks/bench.py` runs 1,000 requests (80% prompt 64/out 16, 20% prompt 1,024/out 128) at three offered loads
over seeds 1–5 for every policy, reporting throughput (tokens/tick), TTFT p50/p95, ITL p95, makespan, peak blocks
and max wait. The ≥10% makespan / better-TTFT target is a **hypothesis** checked per load; all units are simulated.

## Limitations
No GPU execution, tokenizer, HTTP server, distributed serving or speculative decoding. Completion means
`max_new` tokens were generated (no EOS prediction). Not a production SLO.

<!-- series:begin -->
## More systems I've built from scratch

| Area | Projects |
|---|---|
| Storage & data systems | [Strata](https://github.com/ravirs/strata) · [Tidelog](https://github.com/ravirs/tidelog) · [Floe](https://github.com/ravirs/floe) · [Flint](https://github.com/ravirs/flint) · [Watermark](https://github.com/ravirs/watermark) · [Warden](https://github.com/ravirs/warden) · [SnapshotDB](https://github.com/ravirs/snapshotdb) |
| AI infrastructure | [Nearline](https://github.com/ravirs/nearline) · [KVPager](https://github.com/ravirs/kvpager) · [Steadyhand](https://github.com/ravirs/steadyhand) · [Toolgate](https://github.com/ravirs/toolgate) |
| Distributed systems | [Quorum](https://github.com/ravirs/quorum) · [Tandem](https://github.com/ravirs/tandem) · [Burrow](https://github.com/ravirs/burrow) |

Everything else I build (iOS apps, ML/AI tools): **https://ravirs.github.io/**

*Built with [Claude Code](https://claude.com/claude-code) as an AI pair programmer from a written spec, then reviewed and verified with the acceptance tests and benchmarks above.*
<!-- series:end -->
