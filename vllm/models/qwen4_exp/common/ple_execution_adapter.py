# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side execution boundary for Qwen4Exp PLE lookup.

The tested ``HostBackedPLERowProvider`` retrieves FP8 rows from 128 mmap'd
shards, but nothing connected it to the model's token history.  This module
owns that connection, and nothing else:

    token history -> exact ngram ids (host) -> host row retrieval -> bounded
    transfer -> device-ready rows + the matching per-table scale

Every step before the transfer runs on the host, outside any traced JAX
computation.  The device PLE kernel itself is intentionally NOT imported here
(it is Triton/CUDA based); Stream A's ``ple_layer.py`` supplies it by injecting
``compute_fn`` into :meth:`HostBackedPLEExecutionAdapter.forward`.

This module has no torch, JAX, Triton, or CUDA imports.  ``device_put`` is an
injected callable so the boundary stays testable on CPU without acquiring a
device.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .qwen4_exp_ple_host import (
    NUM_SHARDS,
    ROW_BYTES,
    ROWS_PER_SHARD,
    HostBackedPLERowProvider,
    PLERows,
)

# Host -> device transfer hook.  The identity (host-resident numpy) is the
# default so no device is acquired merely by constructing the adapter.
DevicePut = Callable[[np.ndarray], object]


@dataclass(frozen=True)
class TransferStats:
    """Evidence that the transfer was bounded by the request, not the table."""

    requested_rows: int
    unique_rows: int
    transferred_bytes: int
    table_bytes: int

    @property
    def dedup_saved_rows(self) -> int:
        return self.requested_rows - self.unique_rows

    @property
    def table_fraction(self) -> float:
        if self.table_bytes == 0:
            return 0.0
        return self.transferred_bytes / self.table_bytes


@dataclass(frozen=True)
class PLELookup:
    """Device-ready rows plus provenance from the most recent transfer."""

    rows: object
    scales: object
    ngram_ids: np.ndarray
    stats: TransferStats


class HostBackedPLEExecutionAdapter:
    """Connect token history to host-backed PLE row retrieval.

    Args:
        shard_dir: Directory holding ``shard_XXX.bin`` files.
        global_scale: Per-table FP8 checkpoint scale, returned with every
            lookup so rows and scale always correspond to the same table.
        multipliers: Hash multipliers (length ``ngram_context_len + 1``).
            Optional when the caller supplies ngram ids directly.
        heads_vocab_sizes: Per-head prime modulus for each ngram head.
        heads_offsets: Per-head row offset into the global PLE table.
        heads_per_ngram: Heads generated per ngram order.
        ngram_context_len: Number of history tokens consumed per request.
        eos_token_id: Token id that terminates history in a request.
        num_shards, rows_per_shard, row_bytes: Shard layout overrides (used
            by the unit test to build small synthetic shards).
        provider: Pre-built provider; overrides the shard layout arguments.
        device_put: Optional host -> device callable applied to rows/scales.
    """

    def __init__(
        self,
        shard_dir,
        global_scale: float = 1.0,
        *,
        multipliers=None,
        heads_vocab_sizes=None,
        heads_offsets=None,
        heads_per_ngram: int | None = None,
        ngram_context_len: int | None = None,
        eos_token_id: int = 0,
        num_shards: int = NUM_SHARDS,
        rows_per_shard: int = ROWS_PER_SHARD,
        row_bytes: int = ROW_BYTES,
        provider: HostBackedPLERowProvider | None = None,
        device_put: DevicePut | None = None,
    ) -> None:
        self.global_scale = np.asarray(global_scale, dtype=np.float32)
        self.multipliers = (
            None
            if multipliers is None
            else np.asarray(multipliers, dtype=np.int64).reshape(-1)
        )
        self.heads_vocab_sizes = (
            None
            if heads_vocab_sizes is None
            else np.asarray(heads_vocab_sizes, dtype=np.int64).reshape(-1)
        )
        self.heads_offsets = (
            None
            if heads_offsets is None
            else np.asarray(heads_offsets, dtype=np.int64).reshape(-1)
        )
        self.heads_per_ngram = (
            0 if heads_per_ngram is None else int(heads_per_ngram)
        )
        self.ngram_context_len = (
            0 if ngram_context_len is None else int(ngram_context_len)
        )
        self.eos_token_id = int(eos_token_id)
        self.device_put = device_put
        self.provider = (
            provider
            if provider is not None
            else HostBackedPLERowProvider(
                shard_dir,
                num_shards=num_shards,
                rows_per_shard=rows_per_shard,
                row_bytes=row_bytes,
            )
        )
        self.last_lookup: PLELookup | None = None
        self._validate_hash_config()

    def _validate_hash_config(self) -> None:
        """Fail early on an incomplete host-side hash configuration."""
        if self.multipliers is None and (
            self.heads_vocab_sizes is not None or self.heads_offsets is not None
        ):
            raise ValueError("partial PLE hash config: multipliers is required")
        if self.multipliers is None:
            return
        if self.heads_per_ngram <= 0 or self.ngram_context_len <= 0:
            raise ValueError(
                "heads_per_ngram and ngram_context_len must be positive when "
                "host-side ngram hashing is enabled"
            )
        if self.heads_vocab_sizes is None or self.heads_offsets is None:
            raise ValueError("PLE hash config needs heads_vocab_sizes and heads_offsets")
        num_heads = self.ngram_context_len * self.heads_per_ngram
        if self.heads_vocab_sizes.size != num_heads:
            raise ValueError(
                f"heads_vocab_sizes has {self.heads_vocab_sizes.size} entries, "
                f"expected {num_heads}"
            )
        if self.heads_offsets.size != num_heads:
            raise ValueError(
                f"heads_offsets has {self.heads_offsets.size} entries, "
                f"expected {num_heads}"
            )
        if self.multipliers.size < self.ngram_context_len + 1:
            raise ValueError(
                f"multipliers has {self.multipliers.size} entries, expected at "
                f"least {self.ngram_context_len + 1}"
            )

    def prepare_ngram_ids(
        self,
        input_ids,
        query_start_loc,
        ngram_context,
    ) -> np.ndarray:
        """Compute exact ngram row indices on the host (no traced JAX).

        Mirrors ``common/ops/ple.py::_ple_ngram_ids_kernel``: for token ``t``
        in request ``r`` at chunk position ``j``, head ``g`` hashes
        ``id[t]*m[0]`` XOR ``id[t-i]*m[i]`` for each history offset ``i``
        included by that head's ngram order, then maps the hash into the
        head's prime-sized partition.  History tokens come from this step's
        ``input_ids`` when ``j >= i``, otherwise from ``ngram_context[r]``;
        tokens older than the first EOS are replaced by ``eos_token_id``.

        Returns an ``(num_tokens, num_heads)`` int64 array of global row ids.
        """
        if self.multipliers is None:
            raise RuntimeError(
                "prepare_ngram_ids requires the host hash config "
                "(multipliers, heads_vocab_sizes, heads_offsets, "
                "heads_per_ngram, ngram_context_len)"
            )
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        qsl = np.asarray(query_start_loc, dtype=np.int64).reshape(-1)
        ctx = np.asarray(ngram_context, dtype=np.int64)
        if ctx.ndim == 1:
            ctx = ctx.reshape(1, -1)
        num_tokens = ids.size
        num_reqs = qsl.size - 1
        num_heads = self.heads_vocab_sizes.size
        ctx_len = self.ngram_context_len
        if num_reqs < 1:
            raise ValueError("query_start_loc must have at least one request")
        if ctx.shape[1] < ctx_len:
            raise ValueError(
                f"ngram_context has {ctx.shape[1]} history slots, expected {ctx_len}"
            )
        if num_tokens == 0:
            return np.empty((0, num_heads), dtype=np.int64)

        positions = np.arange(num_tokens, dtype=np.int64)
        # Same request resolution as the kernel's binary search on qsl.
        req = np.searchsorted(qsl, positions, side="right") - 1
        np.clip(req, 0, num_reqs - 1, out=req)
        chunk_pos = positions - qsl[req]

        orders = np.arange(num_heads, dtype=np.int64) // self.heads_per_ngram + 2
        with np.errstate(over="ignore"):
            mixed = np.broadcast_to(
                ids[:, None] * self.multipliers[0], (num_tokens, num_heads)
            ).copy()
            crossed = np.zeros(num_tokens, dtype=bool)
            for shift in range(1, ctx_len + 1):
                in_step = chunk_pos >= shift
                step_token = ids[np.maximum(positions - shift, 0)]
                ctx_col = ctx_len - shift + chunk_pos
                ctx_col = np.clip(ctx_col, 0, ctx_len - 1)
                candidate = np.where(in_step, step_token, ctx[req, ctx_col])
                candidate = np.where(
                    crossed, np.int64(self.eos_token_id), candidate
                )
                crossed = crossed | (candidate == self.eos_token_id)
                term = candidate * self.multipliers[shift]
                include = (orders > shift)[None, :]
                mixed ^= np.where(include, term[:, None], np.int64(0))
            remainders = np.remainder(mixed, self.heads_vocab_sizes[None, :])
            return remainders + self.heads_offsets[None, :]

    def retrieve_and_transfer(
        self,
        ngram_ids,
        *,
        device_put: DevicePut | None = None,
    ) -> tuple[object, object]:
        """Retrieve the requested rows and transfer ONLY those rows.

        Distinct ids are read once and then gathered back into the caller's
        id order, so the full 47.7 GiB table is never materialized and no row
        is transferred more than once.  Returns ``(rows, scales)`` with rows
        shaped ``(*ngram_ids.shape, row_bytes)``.
        """
        ids = np.asarray(ngram_ids, dtype=np.int64)
        shape = ids.shape
        flat = ids.reshape(-1)
        unique_ids, inverse = np.unique(flat, return_inverse=True)
        ple_rows: PLERows = self.provider.get_rows(
            unique_ids, global_scale=float(self.global_scale)
        )
        ordered = ple_rows.rows[inverse].reshape(*shape, self.provider.row_bytes)
        stats = TransferStats(
            requested_rows=int(flat.size),
            unique_rows=int(unique_ids.size),
            transferred_bytes=int(unique_ids.size * self.provider.row_bytes),
            table_bytes=int(self.provider.total_rows * self.provider.row_bytes),
        )
        put = device_put if device_put is not None else self.device_put
        rows = ordered if put is None else put(ordered)
        scales = (
            ple_rows.global_scale
            if put is None
            else put(ple_rows.global_scale)
        )
        self.last_lookup = PLELookup(
            rows=rows, scales=scales, ngram_ids=ids.copy(), stats=stats
        )
        return rows, scales

    def forward(
        self,
        hidden_states,
        input_ids,
        query_start_loc,
        ngram_context,
        *,
        compute_fn: Callable[[object, object, object], object] | None = None,
    ):
        """Full PLE forward: host lookup + bounded transfer + device compute.

        With no ``compute_fn`` the device-ready ``(rows, scales)`` are
        returned, which is the A<->C contract.  Stream A injects its device
        PLE kernel as ``compute_fn(rows, scales, hidden_states)``.
        """
        ngram_ids = self.prepare_ngram_ids(
            input_ids, query_start_loc, ngram_context
        )
        rows, scales = self.retrieve_and_transfer(ngram_ids)
        if compute_fn is None:
            return rows, scales
        return compute_fn(rows, scales, hidden_states)

    def close(self) -> None:
        self.provider.close()

    def __enter__(self) -> "HostBackedPLEExecutionAdapter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
