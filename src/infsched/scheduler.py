"""Deterministic tick-based scheduler: arrivals -> admission -> policy -> simulated backend -> accounting.

Time is integer ticks with a fixed token-work allowance (token_budget cost units) per tick; nothing here
is measured GPU time. Execution is serial so any scheduling bug replays exactly from the trace.
"""
from __future__ import annotations

import heapq
from typing import Iterable

from .models import (TERMINAL, Config, Event, InvariantViolation, Request, SchedulerError, State,
                     Status, blocks_for)
from .policies import Context, make_policy, run_order
from .pool import BlockPool


class Scheduler:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg.validate()
        self.policy = make_policy(cfg.policy)
        self.pool = BlockPool(cfg.num_blocks)
        self.tick = 0
        self.states: dict[str, State] = {}
        self.queue: list[State] = []
        self.active: list[State] = []
        self._future: list[tuple[int, int, str]] = []
        self._cancels: dict[int, list[str]] = {}
        self._seq = 0
        self.events: list[Event] = []
        self.timeline: list[dict] = []
        self.invalid_submissions: list[dict] = []
        self._mem_pressure = False  # dynamic mode: freeze admission after a stall until something finishes

    # ---------------------------------------------------------------- client API
    def submit(self, req: Request) -> Status:
        if req.id in self.states:
            self.invalid_submissions.append({"id": req.id, "reason": "duplicate id"})
            self._emit(self.tick, req.id, "duplicate", detail="duplicate id rejected")
            return Status.REJECTED
        state = State(req)
        self.states[req.id] = state
        reason = None
        if req.prompt_tokens <= 0 or req.max_new <= 0:
            reason = "nonpositive token count"
        elif blocks_for(req.prompt_tokens + req.max_new, self.cfg.block_size) > self.cfg.num_blocks:
            reason = "can never fit in KV pool"
        elif len(self.states) > self.cfg.max_requests:
            reason = "request cap exceeded"
        if reason:
            self._terminate(state, Status.REJECTED, max(self.tick, req.arrival), "reject", reason)
            return Status.REJECTED
        self._seq += 1
        heapq.heappush(self._future, (max(req.arrival, self.tick), self._seq, req.id))
        return Status.QUEUED

    def cancel(self, rid: str, at: int | None = None) -> bool:
        state = self.states.get(rid)
        if state is None or state.status in TERMINAL:
            return False
        self._cancels.setdefault(self.tick if at is None else max(at, self.tick), []).append(rid)
        return True

    def status(self, rid: str) -> Status:
        return self.states[rid].status

    def done(self) -> bool:
        return not (self._future or self.queue or self.active)

    # ---------------------------------------------------------------- tick loop
    def blocks_needed(self, s: State) -> int:
        tokens = s.prefill_target + (s.req.max_new - s.generated if self.cfg.reserve == "max" else 0)
        return blocks_for(tokens, self.cfg.block_size)

    def step(self) -> None:
        t = self.tick
        if not self.queue and not self.active and self._future:
            nxt = min([self._future[0][0]] + list(self._cancels))
            if nxt > t:
                t = self.tick = nxt  # idle fast-forward to the next arrival/cancellation
        while self._future and self._future[0][0] <= t:
            _, _, rid = heapq.heappop(self._future)
            s = self.states[rid]
            if s.status is Status.QUEUED:
                self.queue.append(s)
                self._emit(t, rid, "arrive", tokens=s.req.prompt_tokens)
        for k in sorted(k for k in self._cancels if k <= t):
            for rid in self._cancels.pop(k):
                self._cancel_now(rid, t)

        plan = self.policy.choose(self.queue, self.active, self.cfg.token_budget,
                                  Context(t, self.cfg, 0 if self._mem_pressure else self.pool.free,
                                          self.blocks_needed))
        for s in plan.admit:
            need = self.blocks_needed(s)
            if not self.pool.reserve(s.req.id, need):
                continue  # defer: never partially mutate counters
            s.blocks += need
            s.status = Status.RUNNING
            s.admitted = t
            self.queue.remove(s)
            self.active.append(s)
            self._emit(t, s.req.id, "admit", blocks=need)

        cost = prefill_tok = decode_tok = 0
        stalled = False
        for s, kind, n in plan.work:
            if s.status is not Status.RUNNING:
                continue
            if kind == "prefill":
                s.prefilled += n
                s.kv_tokens += n
                cost += n * self.cfg.prefill_weight
                prefill_tok += n
                self._emit(t, s.req.id, "prefill", tokens=n)
                continue
            kv = s.kv_tokens
            extra = blocks_for(kv + 1, self.cfg.block_size) - s.blocks
            if extra > 0:  # only possible in dynamic mode
                if not self.pool.reserve(s.req.id, extra):
                    stalled = True
                    continue
                s.blocks += extra
            s.kv_tokens = kv + 1
            s.generated += 1
            s.decode_ticks.append(t)
            cost += self.cfg.decode_weight
            decode_tok += 1
            if s.first_token is None:
                s.first_token = t
            self._emit(t, s.req.id, "decode", tokens=1)
            if s.generated >= s.req.max_new:
                self._terminate(s, Status.COMPLETED, t, "complete")
        if stalled:
            self._mem_pressure = True
            self._preempt_youngest(t)

        self._check_invariants(cost)
        self.timeline.append({"tick": t, "queue": len(self.queue), "running": len(self.active),
                              "used_blocks": self.pool.used, "cost": cost,
                              "prefill": prefill_tok, "decode": decode_tok})
        self.tick = t + 1

    def run(self, requests: Iterable[Request], cancellations: Iterable[tuple[str, int]] = ()) -> list[Event]:
        for r in requests:
            self.submit(r)
        for rid, at in cancellations:
            self.cancel(rid, at)
        while not self.done():
            if self.tick > self.cfg.max_ticks:
                raise SchedulerError(f"exceeded max_ticks={self.cfg.max_ticks}; possible starvation")
            self.step()
        return self.events

    # ---------------------------------------------------------------- internals
    def _cancel_now(self, rid: str, t: int) -> None:
        s = self.states.get(rid)
        if s is None or s.status in TERMINAL:
            return
        if s in self.queue:
            self.queue.remove(s)
        self._terminate(s, Status.CANCELED, t, "cancel")

    def _preempt_youngest(self, t: int) -> None:
        if len(self.active) < 2:
            raise InvariantViolation("single sequence cannot grow although it fits the pool")
        victim = max(self.active, key=run_order)
        freed = self.pool.release(victim.req.id)
        self.active.remove(victim)
        victim.status, victim.blocks, victim.admitted = Status.QUEUED, 0, None
        victim.prefill_target = victim.req.prompt_tokens + victim.generated  # recompute KV on readmit
        victim.prefilled = victim.kv_tokens = 0
        victim.preemptions += 1
        self.queue.append(victim)
        self._emit(t, victim.req.id, "preempt", blocks=freed, detail="recompute")

    def _terminate(self, s: State, status: Status, t: int, kind: str, reason: str | None = None) -> None:
        if s.status in TERMINAL:
            raise InvariantViolation(f"{s.req.id} terminated twice")
        freed = self.pool.release(s.req.id)
        if s in self.active:
            self.active.remove(s)
            self._mem_pressure = False
        s.status, s.finish, s.reason, s.blocks = status, t, reason, 0
        self._emit(t, s.req.id, kind, blocks=freed, detail=reason or "")

    def _check_invariants(self, cost: int) -> None:
        if cost > self.cfg.token_budget:
            raise InvariantViolation(f"tick {self.tick}: cost {cost} > budget")
        if len(self.active) > self.cfg.max_sequences:
            raise InvariantViolation("too many active sequences")
        self.pool.check()
        if sum(s.blocks for s in self.active) != self.pool.used:
            raise InvariantViolation("block ownership mismatch")
        for s in self.active:
            if s.blocks < blocks_for(s.kv_tokens, self.cfg.block_size):
                raise InvariantViolation(f"{s.req.id} holds fewer blocks than its live tokens")

    def _emit(self, t: int, rid: str, kind: str, tokens: int = 0, blocks: int = 0, detail: str = "") -> None:
        self.events.append(Event(t, rid, kind, tokens, blocks, detail))
