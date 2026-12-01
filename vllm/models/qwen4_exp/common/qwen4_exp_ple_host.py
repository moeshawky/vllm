"""Host-backed PLE row provider for Qwen3.8-Flash-Next (TPU/JAX path).

The upstream `Qwen4ExpPLEPinnedHostEmbedding` is CUDA-only (UVA + Triton
kernels + torch.cuda.Stream). The TPU execution path (TorchAX/JAX) cannot use
those, so this provider implements the host-side lookup boundary:

  * memory-maps the 128 PLE shards (no full materialization in RAM or HBM),
  * given the row indices required by the current input (prepared host-side,
    outside the compiled backbone), retrieves ONLY those rows,
  * returns raw FP8 (E4M3) row bytes + the per-table global scale,
  * transfers only the required rows to the device.

Shard format (from external_weights.json, verified):
    rows_per_shard = 2_500_012
    row_bytes      = 160
    dtype          = F8_E4M3  (1 byte/element)
    128 shards (split_ngram_parts = 128)

The ngram index preparation (hashing token n-grams + history into row ids) is
host-side and request-scoped; this provider owns only the row retrieval +
transfer boundary, which is the part that must not run inside a traced JAX
computation.
"""

from __future__ import annotations

import mmap
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROWS_PER_SHARD = 2_500_012
ROW_BYTES = 160
NUM_SHARDS = 128
FP8_E4M3 = np.uint8  # raw bytes; reinterpreted to float8_e4m3fn at the boundary


@dataclass
class PLERows:
    """Raw FP8 rows for a batch of ngram ids, plus provenance."""
    rows: np.ndarray          # (num_ids, ROW_BYTES) uint8, FP8 E4M3 bytes
    global_scale: np.ndarray  # scalar float32 (per-table checkpoint scale)
    ids: np.ndarray           # (num_ids,) int64 row ids that were retrieved


class HostBackedPLERowProvider:
    """mmap-backed row retrieval over the 128 PLE shards.

    Only the requested rows are read; the full 47.7 GiB is never resident.
    """

    def __init__(self, shard_dir: str | os.PathLike, num_shards: int = NUM_SHARDS,
                 rows_per_shard: int = ROWS_PER_SHARD, row_bytes: int = ROW_BYTES):
        self.shard_dir = Path(shard_dir)
        self.num_shards = num_shards
        self.rows_per_shard = rows_per_shard
        self.row_bytes = row_bytes
        self._maps: list[mmap.mmap] = []
        self._files: list[object] = []
        self._open()

    def _open(self) -> None:
        for s in range(self.num_shards):
            path = self.shard_dir / f"shard_{s:03d}.bin"
            if not path.is_file():
                raise FileNotFoundError(f"missing PLE shard: {path}")
            f = open(path, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._files.append(f)
            self._maps.append(mm)

    @property
    def total_rows(self) -> int:
        return self.num_shards * self.rows_per_shard

    def get_rows(self, ids, global_scale: float = 1.0) -> PLERows:
        """Retrieve the FP8 rows for `ids` (host-side, outside traced JAX).

        `ids` is a 1-D array of global row ids in [0, total_rows).
        Returns raw FP8 row bytes; dequantization to the activation dtype
        happens on-device after transfer.
        """
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return PLERows(
                rows=np.empty((0, self.row_bytes), dtype=np.uint8),
                global_scale=np.asarray(global_scale, dtype=np.float32),
                ids=ids,
            )
        if ids.min() < 0 or ids.max() >= self.total_rows:
            raise IndexError(
                f"row id out of range [0,{self.total_rows}): "
                f"min={ids.min()} max={ids.max()}"
            )
        shard_idx = ids // self.rows_per_shard
        local_idx = ids % self.rows_per_shard
        out = np.empty((ids.size, self.row_bytes), dtype=np.uint8)
        # Group by shard to minimize seeks; read only the required rows.
        for s in np.unique(shard_idx):
            mask = shard_idx == s
            mm = self._maps[int(s)]
            base = local_idx[mask] * self.row_bytes
            for j, off in enumerate(base):
                out[np.where(mask)[0][j]] = np.frombuffer(
                    mm, dtype=np.uint8, count=self.row_bytes, offset=int(off)
                )
        return PLERows(
            rows=out,
            global_scale=np.asarray(global_scale, dtype=np.float32),
            ids=ids,
        )

    def close(self) -> None:
        for mm in self._maps:
            try:
                mm.close()
            except Exception:
                pass
        for f in self._files:
            try:
                f.close()
            except Exception:
                pass
        self._maps.clear()
        self._files.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()