"""Data contracts: Request, State, Config, Event (PRD 01 'Data and interface contracts')."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class Status(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELED = "canceled"
    REJECTED = "rejected"


TERMINAL = frozenset({Status.COMPLETED, Status.CANCELED, Status.REJECTED})
POLICIES = ("static", "continuous", "chunked")


class SchedulerError(Exception):
    """Invalid request or configuration."""


class InvariantViolation(AssertionError):
    """A capacity/accounting invariant broke - always a bug, never expected."""


@dataclass(frozen=True)
class Request:
    id: str
    arrival: int
    prompt_tokens: int
    max_new: int
    priority: int = 0
    deadline: int | None = None

    @staticmethod
    def from_dict(d: dict) -> "Request":
        try:
            req = Request(str(d["id"]), int(d["arrival"]), int(d["prompt_tokens"]),
                          int(d["max_new"]), int(d.get("priority", 0)),
                          None if d.get("deadline") is None else int(d["deadline"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise SchedulerError(f"malformed request {d!r}: {exc}") from exc
        return req


@dataclass
class State:
    req: Request
    status: Status = Status.QUEUED
    prefilled: int = 0
    generated: int = 0
    blocks: int = 0
    kv_tokens: int = 0               # tokens whose KV state is currently materialized
    prefill_target: int = 0          # prompt (+ regenerated tokens after a recompute preemption)
    admitted: int | None = None
    first_token: int | None = None
    finish: int | None = None
    decode_ticks: list[int] = field(default_factory=list)
    reason: str | None = None
    preemptions: int = 0

    def __post_init__(self) -> None:
        self.prefill_target = self.prefill_target or self.req.prompt_tokens

    @property
    def phase(self) -> str:
        return "prefill" if self.prefilled < self.prefill_target else "decode"


@dataclass
class Config:
    max_sequences: int = 16
    token_budget: int = 512
    block_size: int = 16
    num_blocks: int = 1024
    prefill_chunk: int | None = None     # per-request prefill cap per tick (chunked policy default: budget//4)
    policy: str = "continuous"
    prefill_weight: int = 1              # cost units per prefill token
    decode_weight: int = 1               # cost units per decode token
    aging_rate: float = 0.0              # priority points gained per waited tick (chunked policy)
    reserve: str = "max"                 # "max": reserve worst case at admission | "dynamic": grow + preempt
    max_requests: int = 100_000
    max_ticks: int = 5_000_000

    def validate(self) -> "Config":
        if self.policy not in POLICIES:
            raise SchedulerError(f"unknown policy {self.policy!r}; choose from {POLICIES}")
        if self.reserve not in ("max", "dynamic"):
            raise SchedulerError("reserve must be 'max' or 'dynamic'")
        for name in ("max_sequences", "token_budget", "block_size", "num_blocks",
                     "prefill_weight", "decode_weight"):
            if int(getattr(self, name)) <= 0:
                raise SchedulerError(f"{name} must be positive")
        if self.token_budget < max(self.prefill_weight, self.decode_weight):
            raise SchedulerError("token_budget cannot pay for a single token")
        if self.prefill_chunk is not None and self.prefill_chunk <= 0:
            raise SchedulerError("prefill_chunk must be positive")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Event:
    tick: int
    id: str
    kind: str          # arrive|reject|admit|prefill|decode|complete|cancel|preempt
    tokens: int = 0
    blocks: int = 0
    detail: str = ""

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v not in ("", None)}


def blocks_for(tokens: int, block_size: int) -> int:
    return -(-tokens // block_size)  # ceil
