"""CPU tests for the dynamic expert-residency cache against REAL banks.

Verifies:
  - all 512 experts of a layer are reachable through the cache
  - residency is bounded by the byte budget (eviction happens)
  - LRU eviction: a re-accessed expert is a hit, not re-loaded
  - slot mapping is consistent (resident expert -> stable slot)
  - cached record bytes match a direct bank read
  - a 2048-token prefill selecting 484 distinct experts works when the cache
    holds fewer slots (selected count > resident slots)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from .qwen4_exp_expert_cache import ExpertResidencyCache  # noqa: E402
from .qwen4_exp_external_banks import ExpertBankStore, RECORD_SIZE  # noqa: E402

BANKS = "/kaggle/input/datasets/mohamedshawky4340/qwen38-flash-next-expert-banks"


def test_all_512_reachable():
    # budget = 4 experts worth of slots
    with ExpertResidencyCache(BANKS, budget_bytes=4 * RECORD_SIZE) as c:
        for e in range(512):
            rec = c.get(3, e)
            assert rec.gate.shape == (640, 2560)
        assert c.stats.loads == 512
        assert c.resident_count <= 4, c.resident_count
        print(f"[OK] all 512 experts reachable; resident bounded at "
              f"{c.resident_count} slots; loads={c.stats.loads}")


def test_lru_eviction_and_hits():
    with ExpertResidencyCache(BANKS, budget_bytes=2 * RECORD_SIZE) as c:
        c.get(0, 0)   # slot A
        c.get(0, 1)   # slot B
        c.get(0, 0)   # hit on A (refresh)
        assert c.stats.hits == 1
        c.get(0, 2)   # miss -> evict LRU (B)
        assert c.stats.evictions == 1
        # A should still be resident (was refreshed)
        assert c.slot_of(0, 0) is not None
        # B was evicted
        assert c.slot_of(0, 1) is None
        print("[OK] LRU eviction correct; refreshed expert survives")


def test_slot_mapping_stable():
    with ExpertResidencyCache(BANKS, budget_bytes=8 * RECORD_SIZE) as c:
        c.get(1, 10)
        s1 = c.slot_of(1, 10)
        c.get(1, 11)
        c.get(1, 12)
        # 10 still resident (budget 8), slot unchanged
        assert c.slot_of(1, 10) == s1
        print(f"[OK] slot mapping stable (expert 10 -> slot {s1})")


def test_record_matches_direct():
    with ExpertResidencyCache(BANKS, budget_bytes=2 * RECORD_SIZE) as c:
        cached = c.get(7, 42)
    with ExpertBankStore(BANKS) as s:
        direct = s.get(7, 42)
    assert np.array_equal(cached.gate, direct.gate)
    assert np.array_equal(cached.down_scale, direct.down_scale)
    print("[OK] cached record bytes match direct bank read (layer_007/expert_042)")


def test_prefill_exceeds_slots():
    # 484 distinct experts, cache holds 16 slots
    with ExpertResidencyCache(BANKS, budget_bytes=16 * RECORD_SIZE) as c:
        for e in range(484):
            c.get(5, e)
        assert c.stats.loads == 484
        assert c.resident_count <= 16
        assert c.stats.evictions > 0
        print(f"[OK] 484-expert prefill with 16 slots: loads={c.stats.loads} "
              f"evictions={c.stats.evictions} resident={c.resident_count}")


if __name__ == "__main__":
    test_all_512_reachable()
    test_lru_eviction_and_hits()
    test_slot_mapping_stable()
    test_record_matches_direct()
    test_prefill_exceeds_slots()
    print("\nALL EXPERT-RESIDENCY CACHE TESTS PASSED")