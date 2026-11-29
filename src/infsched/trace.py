"""Trace loading/validation and seeded synthetic workload generation."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .models import Request, SchedulerError

MAX_TRACE_REQUESTS = 200_000


def parse_trace(data) -> tuple[list[Request], list[tuple[str, int]]]:
    if isinstance(data, list):
        data = {"requests": data}
    if not isinstance(data, dict) or not isinstance(data.get("requests"), list):
        raise SchedulerError("trace must be a list or {'requests': [...], 'cancellations': [...]}")
    if len(data["requests"]) > MAX_TRACE_REQUESTS:
        raise SchedulerError("trace too large")
    reqs = [Request.from_dict(d) for d in data["requests"]]
    cancels = []
    for c in data.get("cancellations", []):
        try:
            cancels.append((str(c["id"]), int(c["tick"])))
        except (KeyError, TypeError, ValueError) as exc:
            raise SchedulerError(f"malformed cancellation {c!r}") from exc
    return reqs, cancels


def load_trace(path: str | Path):
    return parse_trace(json.loads(Path(path).read_text()))


def generate(n: int = 1000, seed: int = 42, rate: float = 0.25, short=(64, 16), long=(1024, 128),
             long_frac: float = 0.2, priority_frac: float = 0.0) -> dict:
    """Poisson arrivals (rate requests/tick); 80:20 short/long mix by default."""
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        t += rng.expovariate(rate)
        p, o = long if rng.random() < long_frac else short
        reqs.append({"id": f"r{i:05d}", "arrival": int(t), "prompt_tokens": p, "max_new": o,
                     "priority": 1 if rng.random() < priority_frac else 0})
    return {"seed": seed, "rate": rate, "requests": reqs, "cancellations": []}


def demo_trace() -> dict:
    """One long and three short requests, an impossible request and a mid-decode cancellation."""
    return {"requests": [
        {"id": "long", "arrival": 0, "prompt_tokens": 1536, "max_new": 48},
        {"id": "short-a", "arrival": 1, "prompt_tokens": 32, "max_new": 8},
        {"id": "short-b", "arrival": 1, "prompt_tokens": 48, "max_new": 8},
        {"id": "short-c", "arrival": 2, "prompt_tokens": 16, "max_new": 12},
        {"id": "huge", "arrival": 3, "prompt_tokens": 100_000, "max_new": 16},
        {"id": "cancel-me", "arrival": 2, "prompt_tokens": 64, "max_new": 64},
    ], "cancellations": [{"id": "cancel-me", "tick": 9}]}
