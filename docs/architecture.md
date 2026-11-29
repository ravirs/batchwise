# Architecture — LLM Inference Scheduler

```
trace.json ─► trace loader ─► arrival heap ─► admission (policy order, KV reservation)
                                     │
                        policy.choose(queue, active, budget, ctx) ─► Plan(admit, work)
                                     │
               simulated prefill/decode backend (cost = tokens × weight ≤ token_budget)
                                     │
          state transitions + BlockPool accounting ─► Event log ─► metrics/report.json
```

## Tick contract (order inside `Scheduler.step`)
1. Idle fast-forward if nothing is queued/running.
2. Move arrivals (`arrival <= tick`) into the queue; apply due cancellations.
3. `policy.choose` returns admissions (strict policy order: the head blocks if it doesn't fit — no starvation of large
   requests in a finite trace) and work items.
4. Admissions reserve KV blocks all-or-nothing (`ceil(tokens / block_size)`), never partially mutating counters.
5. Prefill chunks run, then decodes (or decode-first for `chunked`). At most one decode token per sequence per tick.
   A sequence that finishes prefill in tick *t* emits its first token in tick *t+1* (`first_token` = first decode).
6. Completions release blocks and emit exactly one terminal event.
7. Invariants are asserted every tick: cost ≤ budget, active ≤ max_sequences, Σ owned blocks = pool.used ≤ capacity,
   every running sequence holds ≥ blocks for its live KV tokens.

## Policies
| policy | admission | budget split | weakness |
|---|---|---|---|
| static | FCFS cohort, only when previous cohort drained | prefill-first | idle slots while the longest member finishes |
| continuous | FCFS, refill freed slots every tick | prefill-first | long prompt monopolises a tick → short TTFT and decode stalls |
| chunked | priority + aging (`priority + aging_rate × waited`) | decode-first, then ≤ `prefill_chunk` per prompt, then leftovers | slightly slower long-prompt prefill |

## Memory modes
* `reserve=max` (default, MVP): admission reserves `prompt + max_new` blocks. Deadlock-free, may idle blocks.
* `reserve=dynamic` (P1): admission reserves prompt blocks only; decode grows on block boundaries. On a stall the
  youngest sequence is preempted (blocks released, later re-prefilled with prompt+generated tokens = recompute) and
  admission freezes until something finishes, which guarantees the oldest sequence progresses.
