"""Scheduling policies behind one interface: policy.choose(queue, active, budget, ctx) -> Plan.

* static     - FCFS cohort: admit only when the previous cohort fully drained; prefill-first.
* continuous - FCFS, refill freed slots every tick; prefill-first (a long prompt can stall decodes).
* chunked    - decode-first, per-request prefill chunks, priority + aging admission order.

Admission is strict in policy order: if the head request does not fit, nothing behind it is admitted,
which keeps large requests from starving under a finite trace (documented trade-off: head-of-line wait).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .models import Config, State


@dataclass
class Context:
    tick: int
    cfg: Config
    free_blocks: int
    blocks_needed: Callable[[State], int]


@dataclass
class Plan:
    admit: list[State] = field(default_factory=list)
    work: list[tuple[State, str, int]] = field(default_factory=list)  # (state, "prefill"|"decode", tokens)
    cost: int = 0


def run_order(s: State) -> tuple:
    return (s.admitted if s.admitted is not None else 1 << 62, s.req.arrival, s.req.id)


class Policy:
    name = "base"
    decode_first = False

    def admission_open(self, active: list[State]) -> bool:
        return True

    def admission_key(self, s: State, ctx: Context) -> tuple:
        return (s.req.arrival, s.req.id)  # FCFS with deterministic tie break

    def prefill_cap(self, ctx: Context) -> int | None:
        return None  # whole remaining prompt, limited only by the tick budget

    def choose(self, queue: list[State], active: list[State], budget: int, ctx: Context) -> Plan:
        plan = Plan()
        if self.admission_open(active):
            slots = ctx.cfg.max_sequences - len(active)
            free = ctx.free_blocks
            for s in sorted(queue, key=lambda s: self.admission_key(s, ctx)):
                need = ctx.blocks_needed(s)
                if slots <= 0 or need > free:
                    break
                plan.admit.append(s)
                slots -= 1
                free -= need
        running = sorted(active, key=run_order) + plan.admit
        left = budget
        pw, dw = ctx.cfg.prefill_weight, ctx.cfg.decode_weight
        decoders = [s for s in running if s.phase == "decode"]
        prefillers = [s for s in running if s.phase == "prefill"]

        def decodes() -> None:
            nonlocal left
            for s in decoders:
                if left < dw:
                    break
                plan.work.append((s, "decode", 1))
                left -= dw

        def prefills() -> None:
            # Pass 1 gives every prefilling request at most `cap` tokens (so short prompts are not stuck
            # behind a long one); pass 2 hands any leftover budget out in order (work-conserving).
            nonlocal left
            cap = self.prefill_cap(ctx)
            planned: dict[str, int] = {}
            for limit in ([cap, None] if cap else [None]):
                for s in prefillers:
                    rem = s.prefill_target - s.prefilled - planned.get(s.req.id, 0)
                    n = min(rem, left // pw, limit or budget)
                    if n > 0:
                        planned[s.req.id] = planned.get(s.req.id, 0) + n
                        left -= n * pw
            plan.work.extend((s, "prefill", planned[s.req.id]) for s in prefillers if s.req.id in planned)

        if self.decode_first:
            decodes()
            prefills()
        else:
            prefills()
            decodes()
        plan.cost = budget - left
        return plan


class StaticPolicy(Policy):
    name = "static"

    def admission_open(self, active: list[State]) -> bool:
        return not active  # wait for the whole cohort to drain


class ContinuousPolicy(Policy):
    name = "continuous"


class ChunkedPolicy(Policy):
    name = "chunked"
    decode_first = True

    def admission_key(self, s: State, ctx: Context) -> tuple:
        waited = max(0, ctx.tick - s.req.arrival)
        return (-(s.req.priority + ctx.cfg.aging_rate * waited), s.req.arrival, s.req.id)

    def prefill_cap(self, ctx: Context) -> int | None:
        return ctx.cfg.prefill_chunk or max(1, ctx.cfg.token_budget // 4)


POLICY_TYPES = {p.name: p for p in (StaticPolicy, ContinuousPolicy, ChunkedPolicy)}


def make_policy(name: str) -> Policy:
    return POLICY_TYPES[name]()
