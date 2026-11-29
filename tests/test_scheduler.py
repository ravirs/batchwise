"""Acceptance tests T01-T05 (PRD 01) plus validation/regression tests."""
import json

import pytest

from infsched import Config, Request, Scheduler, Status
from infsched.cli import main
from infsched.metrics import summarize
from infsched.models import SchedulerError
from infsched.trace import generate, parse_trace

TERMINAL_KINDS = {"complete", "cancel", "reject"}


def run(cfg, reqs, cancels=()):
    s = Scheduler(cfg)
    s.run(reqs, cancels)
    return s


def terminal_counts(s):
    counts = {}
    for e in s.events:
        if e.kind in TERMINAL_KINDS:
            counts[e.id] = counts.get(e.id, 0) + 1
    return counts


def test_t01_single_request_prefill_then_three_decodes():
    s = run(Config(token_budget=4, max_sequences=1), [Request("a", 0, 8, 3)])
    kinds = [(e.tick, e.kind, e.tokens) for e in s.events if e.kind in ("prefill", "decode", "complete")]
    assert kinds == [(0, "prefill", 4), (1, "prefill", 4), (2, "decode", 1), (3, "decode", 1),
                     (4, "decode", 1), (4, "complete", 0)]
    first_decode = next(e.tick for e in s.events if e.kind == "decode")
    arrival = next(e.tick for e in s.events if e.kind == "arrive")
    assert s.states["a"].first_token - 0 == first_decode - arrival == 2  # TTFT recomputed from the log
    assert s.status("a") is Status.COMPLETED and s.pool.used == 0


def test_t02_static_cohort_vs_continuous_replacement():
    reqs = [Request("long", 0, 16, 20), Request("s1", 0, 4, 2), Request("s2", 0, 4, 2)]
    base = dict(max_sequences=2, token_budget=64)
    st = run(Config(policy="static", **base), reqs)
    co = run(Config(policy="continuous", **base), reqs)
    # static: s2 only admitted after the whole first cohort (long, s1) drained
    assert st.states["s2"].admitted > st.states["long"].finish
    # continuous: s2 takes the slot freed by s1 on the next tick
    assert co.states["s2"].admitted == co.states["s1"].finish + 1
    assert summarize(st)["generated_tokens"] == summarize(co)["generated_tokens"] == 24
    assert summarize(co)["makespan_ticks"] <= summarize(st)["makespan_ticks"]


def test_t03_infeasible_duplicate_and_cancellations():
    cfg = Config(max_sequences=2, token_budget=16, block_size=4, num_blocks=24)
    s = Scheduler(cfg)
    assert s.submit(Request("huge", 0, 1000, 10)) is Status.REJECTED       # needs 253 blocks > 24
    assert s.submit(Request("a", 0, 8, 30)) is Status.QUEUED
    assert s.submit(Request("a", 1, 4, 4)) is Status.REJECTED               # duplicate id
    assert s.submit(Request("b", 0, 8, 30)) is Status.QUEUED
    assert s.submit(Request("c", 0, 4, 4)) is Status.QUEUED                 # waits: slots full
    assert s.submit(Request("neg", 0, 0, 4)) is Status.REJECTED
    s.cancel("c", at=1)   # cancel while queued
    s.cancel("b", at=6)   # cancel during decode
    s.run([])
    assert s.status("c") is Status.CANCELED and s.status("b") is Status.CANCELED
    assert s.states["b"].generated > 0                                       # it really was decoding
    assert s.status("a") is Status.COMPLETED and s.states["a"].generated == 30
    assert all(n == 1 for n in terminal_counts(s).values())
    assert set(terminal_counts(s)) == {"huge", "a", "b", "c", "neg"}
    assert s.pool.used == 0 and not s.pool.owned                             # no leaked blocks
    assert s.invalid_submissions == [{"id": "a", "reason": "duplicate id"}]


@pytest.mark.parametrize("policy", ["static", "continuous", "chunked"])
@pytest.mark.parametrize("reserve", ["max", "dynamic"])
def test_t04_overload_bounds_progress_and_replay(policy, reserve):
    trace = generate(n=150, seed=7, rate=2.0, short=(40, 8), long=(300, 40))
    cfg = Config(policy=policy, reserve=reserve, max_sequences=6, token_budget=128, block_size=16,
                 num_blocks=48)
    reqs, _ = parse_trace(trace)
    s1, s2 = run(cfg, reqs), run(cfg, reqs)
    for row in s1.timeline:
        assert row["cost"] <= cfg.token_budget
        assert row["running"] <= cfg.max_sequences
        assert row["used_blocks"] <= cfg.num_blocks
    assert all(st.status is Status.COMPLETED for st in s1.states.values())   # finite feasible trace drains
    assert [e.to_dict() for e in s1.events] == [e.to_dict() for e in s2.events]  # deterministic replay
    assert s1.pool.used == 0


def test_t05_aging_reduces_wait_of_old_low_priority_request():
    reqs = [Request("old", 0, 32, 4, priority=0)] + \
           [Request(f"hot{i:02d}", 1 + i // 4, 32, 4, priority=5) for i in range(60)]
    base = dict(policy="chunked", max_sequences=1, token_budget=64)
    waits = {}
    for rate in (0.0, 1.0):
        s = run(Config(aging_rate=rate, **base), [Request("blocker", 0, 8, 2)] + reqs)
        waits[rate] = s.states["old"].admitted - 0
        assert all(st.status is Status.COMPLETED for st in s.states.values())  # nobody starved
    assert waits[1.0] < waits[0.0]
    print(f"old-request admission wait without aging={waits[0.0]} ticks, with aging={waits[1.0]} ticks")


def test_dynamic_mode_preempts_and_recomputes_without_leaks():
    reqs = [Request(f"r{i}", 0, 16, 48) for i in range(4)]
    s = run(Config(reserve="dynamic", max_sequences=4, token_budget=64, block_size=16, num_blocks=8), reqs)
    assert sum(st.preemptions for st in s.states.values()) > 0
    assert all(st.status is Status.COMPLETED and st.generated == 48 for st in s.states.values())
    assert s.pool.used == 0


def test_config_and_trace_validation():
    with pytest.raises(SchedulerError):
        Config(policy="magic").validate()
    with pytest.raises(SchedulerError):
        Config(token_budget=0).validate()
    with pytest.raises(SchedulerError):
        parse_trace({"requests": [{"id": "x"}]})


def test_cli_gen_simulate_and_compare(tmp_path, capsys):
    trace = tmp_path / "t.json"
    out = tmp_path / "r.json"
    assert main(["gen-trace", "--n", "40", "--seed", "3", "--out", str(trace)]) == 0
    assert main(["simulate", "--trace", str(trace), "--policy", "chunked", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["summary"]["counts"]["completed"] == 40 and rep["config"]["policy"] == "chunked"
    assert main(["compare", "--trace", str(trace)]) == 0
    assert "continuous" in capsys.readouterr().out
