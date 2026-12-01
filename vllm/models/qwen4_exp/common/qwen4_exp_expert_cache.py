"""Dynamic routed-expert residency cache for Qwen3.8-Flash-Next (TPU path).

Keeps the core resident and as many complete expert layers as the HBM budget
permits; dynamically fetches missing expert records from the host banks and
evicts least-recently-used slots when the budget is exceeded. All 512 experts
per layer remain reachable; routing is never truncated.

The cache is host-side bookkeeping (slot map + LRU + byte budget). The actual
HBM allocation and device transfer happen at the TorchAX/JAX boundary; this
module owns the residency/eviction/slot-mapping contract and is CPU-testable.

Record geometry (from external_weights.json): 4_915_800 bytes/expert.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from .qwen4_exp_external_banks import ExpertBankStore, ExpertRecord, RECORD_SIZE

EXPERTS_PER_LAYER = 512
NUM_LAYERS = 48


@dataclass
class ResidencyStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    loads: int = 0
    bytes_loaded: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass
class ExpertResidencyCache:
    """LRU expert cache with a byte budget and per-layer slot mapping.

    `budget_bytes` is the HBM available for resident expert records (per chip).
    Slots are allocated lazily; when a new record would exceed the budget the
    least-recently-used slot is evicted (its expert becomes non-resident and is
    re-fetched on next access).
    """
    bank_dir: str | os.PathLike
    budget_bytes: int
    record_size: int = RECORD_SIZE
    experts_per_layer: int = EXPERTS_PER_LAYER
    num_layers: int = NUM_LAYERS
    stats: ResidencyStats = field(default_factory=ResidencyStats)

    def __post_init__(self):
        self._store = ExpertBankStore(self.bank_dir, layers=self.num_layers,
                                      experts=self.experts_per_layer,
                                      record_size=self.record_size)
        # slot -> (layer, expert)
        self._slots: OrderedDict[int, tuple[int, int]] = OrderedDict()
        self._resident: dict[tuple[int, int], int] = {}  # (layer,expert)->slot
        self._next_slot = 0
        self._used_bytes = 0

    @property
    def resident_count(self) -> int:
        return len(self._slots)

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def _evict_one(self) -> None:
        if not self._slots:
            raise RuntimeError("cannot evict: no resident slots")
        slot, (layer, expert) = self._slots.popitem(last=False)  # LRU
        del self._resident[(layer, expert)]
        self._used_bytes -= self.record_size
        self.stats.evictions += 1

    def get(self, layer: int, expert: int) -> ExpertRecord:
        key = (layer, expert)
        slot = self._resident.get(key)
        if slot is not None:
            # refresh LRU
            self._slots.move_to_end(slot)
            self.stats.hits += 1
            return self._store.get(layer, expert)
        # miss: make room
        self.stats.misses += 1
        while self._used_bytes + self.record_size > self.budget_bytes and self._slots:
            self._evict_one()
        if self.record_size > self.budget_bytes:
            raise ValueError(
                f"record_size {self.record_size} exceeds budget {self.budget_bytes}"
            )
        slot = self._next_slot
        self._next_slot += 1
        self._slots[slot] = key
        self._resident[key] = slot
        self._used_bytes += self.record_size
        self.stats.loads += 1
        self.stats.bytes_loaded += self.record_size
        return self._store.get(layer, expert)

    def slot_of(self, layer: int, expert: int) -> int | None:
        return self._resident.get((layer, expert))

    def resident_experts(self, layer: int) -> list[int]:
        return [e for (l, e) in self._resident if l == layer]

    def close(self) -> None:
        self._store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()