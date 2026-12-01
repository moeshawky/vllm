"""CPU tests for the host-backed PLE execution boundary.

Proves: exact host-side ngram indices (prefill + decode, against an
independent reference), exact FP8 row identities, bounded transfer (distinct
rows only, gathered back in request order), scale correspondence, and one real
lookup against the 128-shard checkpoint.
"""

from __future__ import annotations

import numpy as np
import pytest

from .ple_execution_adapter import HostBackedPLEExecutionAdapter
from .qwen4_exp_ple_host import (
    ROWS_PER_SHARD,
    ROW_BYTES,
    HostBackedPLERowProvider,
)

PLE = "/kaggle/input/datasets/mohamedshawky4340/qwen38-flash-next-ple-shards"

# ctx_len=2, heads_per_ngram=2 -> 4 heads; primes partition 48 rows.
CFG = dict(
    multipliers=[11, 13, 17],
    heads_vocab_sizes=[7, 11, 13, 17],
    heads_offsets=[0, 7, 18, 31],
    heads_per_ngram=2,
    ngram_context_len=2,
    eos_token_id=987654,  # never appears in the test token streams
    num_shards=4,
    rows_per_shard=64,
    row_bytes=16,
)


def _oracle_ngram_ids(ids, qsl, ctx, multipliers, sizes, offsets, hpn, eos):
    """Independent nvidia-CPU-style reference, not the adapter's algorithm."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    qsl = np.asarray(qsl, dtype=np.int64).reshape(-1)
    ctx = np.asarray(ctx, dtype=np.int64)
    multipliers = np.asarray(multipliers, dtype=np.int64)
    sizes = np.asarray(sizes, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int64)
    t_count, r_count, ctx_len = ids.size, qsl.size - 1, ctx.shape[1]
    positions = np.arange(t_count, dtype=np.int64)
    req = np.clip(np.searchsorted(qsl, positions, side="right") - 1, 0, r_count - 1)
    cols = np.clip(positions - qsl[req], 0, t_count - 1)
    packed = np.full((r_count, t_count), eos, dtype=np.int64)
    packed[req, cols] = ids
    context = np.concatenate([ctx[:r_count], packed], axis=1)
    width = context.shape[1]
    p = np.arange(width, dtype=np.int64)
    eos_pos = np.where(context == eos, p, -1)
    prev = np.maximum.accumulate(eos_pos, axis=1)
    prev = np.concatenate([np.full((r_count, 1), -1), prev[:, :-1]], axis=1)
    pos_in_seg = p[None, :] - prev - 1
    blocks = []
    for ngram in range(2, ctx_len + 2):
        start, end = (ngram - 2) * hpn, (ngram - 1) * hpn
        mixed = context * multipliers[0]
        for i in range(1, ngram):
            source = p - i
            shifted = context[:, np.clip(source, 0, width - 1)]
            valid = (source[None, :] >= 0) & (pos_in_seg >= i)
            shifted = np.where(valid, shifted, eos)
            mixed = np.bitwise_xor(mixed, shifted * multipliers[i])
        block = (
            np.remainder(mixed[..., None], sizes[start:end][None, None, :])
            + offsets[start:end][None, None, :]
        )
        blocks.append(block[req, cols + ctx_len])
    return np.concatenate(blocks, axis=-1)


@pytest.fixture
def shard_dir(tmp_path):
    """Small synthetic shards whose bytes encode their global row id."""
    directory = tmp_path / "shards"
    directory.mkdir()
    for shard in range(CFG["num_shards"]):
        buf = bytearray()
        for local in range(CFG["rows_per_shard"]):
            gid = shard * CFG["rows_per_shard"] + local
            buf.extend(((gid * 7 + j) & 0xFF) for j in range(CFG["row_bytes"]))
        (directory / f"shard_{shard:03d}.bin").write_bytes(buf)
    return directory


def _adapter(shard_dir, **overrides):
    cfg = dict(CFG)
    cfg.update(overrides)
    return HostBackedPLEExecutionAdapter(shard_dir, global_scale=0.5, **cfg)


def test_prefill_ngram_ids_match_reference(shard_dir):
    # Two requests: [0,4) and [4,10); history is request-specific.
    ids = np.array([3, 5, 8, 21, 34, 55, 89, 144, 233, 377], dtype=np.int64)
    qsl = np.array([0, 4, 10], dtype=np.int64)
    ctx = np.array([[1, 2], [9, 10]], dtype=np.int64)
    with _adapter(shard_dir) as adapter:
        got = adapter.prepare_ngram_ids(ids, qsl, ctx)
    expected = _oracle_ngram_ids(
        ids, qsl, ctx, CFG["multipliers"], CFG["heads_vocab_sizes"],
        CFG["heads_offsets"], CFG["heads_per_ngram"], CFG["eos_token_id"],
    )
    assert got.shape == (ids.size, 4)
    assert got.dtype == np.int64
    assert np.array_equal(got, expected), (got, expected)
    print("[OK] prefill ngram ids exact (chunk positions 0..5, two requests)")


def test_decode_single_token_ngram_ids_match_reference(shard_dir):
    # One generated token per request: every ngram must come from history.
    ids = np.array([7, 11, 13], dtype=np.int64)
    qsl = np.array([0, 1, 2, 3], dtype=np.int64)
    ctx = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int64)
    with _adapter(shard_dir) as adapter:
        got = adapter.prepare_ngram_ids(ids, qsl, ctx)
    expected = _oracle_ngram_ids(
        ids, qsl, ctx, CFG["multipliers"], CFG["heads_vocab_sizes"],
        CFG["heads_offsets"], CFG["heads_per_ngram"], CFG["eos_token_id"],
    )
    assert np.array_equal(got, expected), (got, expected)
    # Decode tokens at chunk_pos=0 must depend on both history slots.
    assert not np.array_equal(got[0], got[1])
    print("[OK] decode ngram ids exact (history-only, one token per request)")


def test_eos_history_is_masked(shard_dir):
    ids = np.array([5, 6], dtype=np.int64)
    qsl = np.array([0, 2], dtype=np.int64)
    ctx = np.array([[7, 2], [3, 4]], dtype=np.int64)  # 2 is eos in this test
    with _adapter(shard_dir, eos_token_id=2) as adapter:
        got = adapter.prepare_ngram_ids(ids, qsl, ctx)
    expected = _oracle_ngram_ids(
        ids, qsl, ctx, CFG["multipliers"], CFG["heads_vocab_sizes"],
        CFG["heads_offsets"], CFG["heads_per_ngram"], 2,
    )
    assert np.array_equal(got, expected), (got, expected)
    print("[OK] EOS in history masked identically to the reference")


def test_exact_row_retrieval_and_identity(shard_dir):
    # Known token stream -> exact ids -> exact FP8 rows, including shard edges.
    ids = np.array([10, 20, 30, 40], dtype=np.int64)
    qsl = np.array([0, 2, 4], dtype=np.int64)
    ctx = np.array([[1, 2], [3, 4]], dtype=np.int64)
    with _adapter(shard_dir) as adapter:
        ngram_ids = adapter.prepare_ngram_ids(ids, qsl, ctx)
        rows, scales = adapter.retrieve_and_transfer(ngram_ids)
    assert rows.shape == (*ngram_ids.shape, CFG["row_bytes"])
    assert np.all(scales == np.float32(0.5)), "scale does not match the table"
    flat_ids = ngram_ids.reshape(-1)
    for j, gid in enumerate(flat_ids):
        expected_row = np.array(
            [(int(gid) * 7 + k) & 0xFF for k in range(CFG["row_bytes"])],
            dtype=np.uint8,
        )
        assert np.array_equal(rows.reshape(-1, CFG["row_bytes"])[j], expected_row)
    print(f"[OK] {flat_ids.size} rows retrieved; every FP8 row matches its id")


def test_bounded_transfer_dedup_and_gather_order(shard_dir):
    # All heads of all tokens map to the same id: only ONE row may be read.
    ngram_ids = np.full((3, 4), 5, dtype=np.int64)
    seen = []

    def counting_put(array):
        seen.append(np.asarray(array).shape)
        return array

    with _adapter(shard_dir, device_put=counting_put) as adapter:
        rows, scales = adapter.retrieve_and_transfer(ngram_ids)
        stats = adapter.last_lookup.stats
    assert stats.requested_rows == 12
    assert stats.unique_rows == 1
    assert stats.dedup_saved_rows == 11
    assert stats.transferred_bytes == CFG["row_bytes"]
    assert stats.table_bytes == CFG["num_shards"] * CFG["rows_per_shard"] * CFG["row_bytes"]
    assert stats.table_fraction < 0.01
    assert np.all(rows == rows[0, 0]), "gather order duplicated the wrong row"
    assert np.all(scales == np.float32(0.5))
    assert seen[0] == (3, 4, CFG["row_bytes"]), seen
    print(
        f"[OK] bounded transfer: 12 requested -> 1 unique row "
        f"({stats.transferred_bytes}/{stats.table_bytes} bytes)"
    )


def test_forward_injects_device_compute(shard_dir):
    ids = np.array([1, 2, 3, 4], dtype=np.int64)
    qsl = np.array([0, 4], dtype=np.int64)
    ctx = np.array([[5, 6]], dtype=np.int64)
    hidden = np.arange(4, dtype=np.float32).reshape(4, 1)
    calls = []

    def compute_fn(rows, scales, hidden_states):
        calls.append((rows.shape, float(np.asarray(scales)), hidden_states.shape))
        return "computed"

    with _adapter(shard_dir) as adapter:
        result = adapter.forward(hidden, ids, qsl, ctx, compute_fn=compute_fn)
    assert result == "computed"
    assert calls == [((4, 4, CFG["row_bytes"]), 0.5, (4, 1))], calls
    print("[OK] forward completes lookup + transfer + injected device compute")


def test_real_shard_lookup_identity_and_bounded_transfer():
    """Minimum executable result: a real 160-byte FP8 PLE lookup."""
    ids = np.array([11, 22, 33], dtype=np.int64)
    qsl = np.array([0, 3], dtype=np.int64)
    ctx = np.array([[1, 2]], dtype=np.int64)
    cfg = dict(CFG)
    cfg.pop("num_shards")
    cfg.pop("rows_per_shard")
    cfg.pop("row_bytes")
    with HostBackedPLERowProvider(PLE) as provider, \
            HostBackedPLEExecutionAdapter(
                PLE, global_scale=0.25, provider=provider, **cfg
            ) as adapter:
        ngram_ids = adapter.prepare_ngram_ids(ids, qsl, ctx)
        rows, scales = adapter.retrieve_and_transfer(ngram_ids)
        expected = provider.get_rows(
            np.unique(ngram_ids.reshape(-1)), global_scale=0.25
        )
        unique, inverse = np.unique(ngram_ids.reshape(-1), return_inverse=True)
        oracle = expected.rows[inverse].reshape(*ngram_ids.shape, ROW_BYTES)
        stats = adapter.last_lookup.stats
    assert rows.shape == (3, 4, ROW_BYTES)
    assert np.array_equal(rows, oracle), "retrieved rows differ from real shards"
    assert np.all(scales == np.float32(0.25))
    assert stats.unique_rows == stats.requested_rows - stats.dedup_saved_rows
    assert stats.transferred_bytes == stats.unique_rows * ROW_BYTES
    assert stats.table_bytes == 128 * ROWS_PER_SHARD * ROW_BYTES
    assert stats.table_fraction < 1e-4
    print(
        f"[OK] real lookup: {stats.unique_rows}/{stats.requested_rows} rows, "
        f"{stats.transferred_bytes} bytes of {stats.table_bytes} "
        f"({stats.table_fraction:.2e} of table)"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
