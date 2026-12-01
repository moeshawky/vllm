"""CPU tests for the host-backed PLE row provider against REAL shards.

Verifies:
  - provider opens all 128 shards and reports the correct total row count
  - get_rows returns only the requested rows (no full materialization)
  - a real row (shard_005, the validation spot-check) decodes to 160 FP8 bytes
  - two distinct ids return distinct rows; repeated id is stable
  - out-of-range ids raise
  - memory footprint stays bounded (only requested rows allocated)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from .qwen4_exp_ple_host import (  # noqa: E402
    HostBackedPLERowProvider, ROWS_PER_SHARD, ROW_BYTES, NUM_SHARDS,
)

PLE = "/kaggle/input/datasets/mohamedshawky4340/qwen38-flash-next-ple-shards"


def test_open_and_total():
    with HostBackedPLERowProvider(PLE) as p:
        assert p.num_shards == NUM_SHARDS == 128
        assert p.rows_per_shard == ROWS_PER_SHARD
        assert p.row_bytes == ROW_BYTES
        assert p.total_rows == 128 * ROWS_PER_SHARD
        print(f"[OK] opened 128 shards; total_rows={p.total_rows}")


def test_real_row_retrieval():
    with HostBackedPLERowProvider(PLE) as p:
        # shard_005 spot-check: first row of shard 5
        gid = 5 * ROWS_PER_SHARD
        res = p.get_rows([gid], global_scale=0.5)
        assert res.rows.shape == (1, ROW_BYTES), res.rows.shape
        assert res.rows.dtype == np.uint8
        assert res.global_scale == np.float32(0.5)
        # only 160 bytes allocated for the batch
        assert res.rows.nbytes == ROW_BYTES
        print("[OK] real row shard_005[0] retrieved (160 FP8 bytes); "
              "only requested rows allocated")


def test_independence_and_stability():
    with HostBackedPLERowProvider(PLE) as p:
        a = p.get_rows([0, 1, 2]).rows
        b = p.get_rows([0, 1, 2]).rows
        assert np.array_equal(a, b), "repeat read not stable"
        c = p.get_rows([3]).rows
        assert not np.array_equal(a[0], c[0]), "distinct ids returned identical rows"
        print("[OK] retrieval independent and stable")


def test_out_of_range():
    with HostBackedPLERowProvider(PLE) as p:
        try:
            p.get_rows([p.total_rows])
        except IndexError:
            print("[OK] out-of-range id raises IndexError")
            return
        raise AssertionError("expected IndexError for out-of-range id")


def test_bounded_footprint():
    """Requesting 484 rows (one 2048-token prefill's distinct experts) must
    allocate ~484*160 bytes, not the full table."""
    with HostBackedPLERowProvider(PLE) as p:
        ids = np.arange(484) % p.total_rows
        res = p.get_rows(ids)
        assert res.rows.nbytes == 484 * ROW_BYTES
        assert res.rows.nbytes < 1_000_000
        print(f"[OK] 484-row batch = {res.rows.nbytes} bytes "
              f"(bounded; full table is {p.total_rows*ROW_BYTES} bytes)")


if __name__ == "__main__":
    test_open_and_total()
    test_real_row_retrieval()
    test_independence_and_stability()
    test_out_of_range()
    test_bounded_footprint()
    print("\nALL HOST-BACKED PLE PROVIDER TESTS PASSED")