"""Per-request records and aggregate report. All latencies are in simulated ticks."""
from __future__ import annotations

from .models import Status
from .scheduler import Scheduler


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, -(-int(p * len(ordered)) // 100) - 1))  # nearest-rank
    return ordered[k]


def request_records(s: Scheduler) -> list[dict]:
    out = []
    for st in s.states.values():
        r = st.req
        gaps = [b - a for a, b in zip(st.decode_ticks, st.decode_ticks[1:])]
        out.append({
            "id": r.id, "status": st.status.value, "arrival": r.arrival, "prompt_tokens": r.prompt_tokens,
            "max_new": r.max_new, "priority": r.priority, "admitted": st.admitted,
            "first_token": st.first_token, "finish": st.finish, "generated": st.generated,
            "ttft": None if st.first_token is None else st.first_token - r.arrival,
            "e2e": None if st.status is not Status.COMPLETED else st.finish - r.arrival,
            "max_gap": max(gaps) if gaps else None, "preemptions": st.preemptions, "reason": st.reason,
            "deadline_met": None if r.deadline is None or st.finish is None else st.finish <= r.deadline,
        })
    return out


def summarize(s: Scheduler) -> dict:
    recs = request_records(s)
    done = [r for r in recs if r["status"] == "completed"]
    gaps = [b - a for st in s.states.values() for a, b in zip(st.decode_ticks, st.decode_ticks[1:])]
    waits = [(st.first_token if st.first_token is not None else s.tick) - st.req.arrival
             for st in s.states.values() if st.status is not Status.REJECTED]
    arrivals = [r["arrival"] for r in recs if r["status"] != "rejected"]
    finishes = [r["finish"] for r in done]
    makespan = (max(finishes) - min(arrivals) + 1) if finishes else 0
    generated = sum(r["generated"] for r in recs)
    busy = [row for row in s.timeline]
    counts = {k.value: 0 for k in Status}
    for r in recs:
        counts[r["status"]] += 1
    return {
        "policy": s.cfg.policy, "counts": counts, "makespan_ticks": makespan,
        "generated_tokens": generated,
        "throughput_tokens_per_tick": round(generated / makespan, 4) if makespan else 0.0,
        "ttft_p50": percentile([r["ttft"] for r in done], 50),
        "ttft_p95": percentile([r["ttft"] for r in done], 95),
        "itl_p95": percentile(gaps, 95),
        "e2e_p50": percentile([r["e2e"] for r in done], 50),
        "e2e_p95": percentile([r["e2e"] for r in done], 95),
        "max_wait": max(waits) if waits else 0,
        "peak_blocks": s.pool.peak,
        "slot_utilization": round(sum(b["running"] for b in busy) / (len(busy) * s.cfg.max_sequences), 4)
        if busy else 0.0,
        "preemptions": sum(r["preemptions"] for r in recs),
        "deadline_misses": sum(1 for r in recs if r["deadline_met"] is False),
        "unfinished": [r["id"] for r in recs if r["status"] in ("queued", "running")],
        "units": "simulated ticks / token-cost units (not GPU time)",
    }


def report(s: Scheduler) -> dict:
    return {"config": s.cfg.to_dict(), "summary": summarize(s), "requests": request_records(s),
            "invalid_submissions": s.invalid_submissions}


def utilization_strip(s: Scheduler, width: int = 72) -> str:
    """ASCII slot-utilization timeline (one char per bucket of ticks)."""
    tl = s.timeline
    if not tl:
        return ""
    bucket = max(1, -(-len(tl) // width))
    chars = " .:-=+*#%@"
    out = []
    for i in range(0, len(tl), bucket):
        part = tl[i:i + bucket]
        u = sum(r["running"] for r in part) / (len(part) * s.cfg.max_sequences)
        out.append(chars[min(len(chars) - 1, round(u * (len(chars) - 1)))])
    return "".join(out)
