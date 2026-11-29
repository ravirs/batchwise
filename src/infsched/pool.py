"""KV block pool with all-or-nothing reservation (never partially mutates counters)."""
from __future__ import annotations

from .models import InvariantViolation


class BlockPool:
    def __init__(self, num_blocks: int) -> None:
        self.capacity = num_blocks
        self.owned: dict[str, int] = {}
        self.used = 0
        self.peak = 0

    @property
    def free(self) -> int:
        return self.capacity - self.used

    def can_reserve(self, n: int) -> bool:
        return 0 <= n <= self.free

    def reserve(self, owner: str, n: int) -> bool:
        """Reserve n more blocks for owner. Returns False (and changes nothing) if they don't fit."""
        if n < 0:
            raise ValueError("negative reservation")
        if n > self.free:
            return False
        self.owned[owner] = self.owned.get(owner, 0) + n
        self.used += n
        self.peak = max(self.peak, self.used)
        return True

    def release(self, owner: str) -> int:
        n = self.owned.pop(owner, 0)
        self.used -= n
        if self.used < 0:
            raise InvariantViolation("block pool underflow (double release?)")
        return n

    def check(self) -> None:
        if self.used != sum(self.owned.values()) or not 0 <= self.used <= self.capacity:
            raise InvariantViolation(f"pool accounting broken: used={self.used} owned={self.owned}")
