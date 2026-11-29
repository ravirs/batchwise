# 01 · LLM Inference Scheduler

Deterministic, GPU-free simulator for comparing LLM serving schedulers: **FCFS static batching**, **continuous
batching** and **chunked prefill with aging**, all with KV-block memory admission. Built to the PRD in
`claudeprojects/01_llm_inference_scheduler.pdf`.

## Quickstart
```bash
cd projects/01-llm-inference-scheduler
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
