"""Manifest-driven external expert-bank reader for Qwen3.8-Flash-Next FP8.

Reconstructed component (candidate recovery path). Reads the split-storage
expert banks produced by the checkpoint assembler, one record per expert,
without materializing the full 112 GiB store.

Record layout (from external_weights.json, verified against real artifacts):
    record_size_bytes = 4_915_800
    gate_proj.weight            offset 0        size 1_638_400  (FP8 E4M3, 640x2560)
    up_proj.weight              offset 1_638_400 size 1_638_400 (FP8 E4M3, 640x2560)
    down_proj.weight            offset 3_276_800 size 1_638_400 (FP8 E4M3, 2560x640)
    gate_proj.weight_scale_inv  offset 4_915_200 size 200  (100 BF16, 5x20)
    up_proj.weight_scale_inv    offset 4_915_400 size 200  (100 BF16, 5x20)
    down_proj.weight_scale_inv  offset 4_915_600 size 200  (100 BF16, 20x5)

Scales are stored as raw BF16 (2-byte) little-endian; reinterpret before
reshaping. Weights keep their original FP8 (uint8) bytes.

Public API:
    ExpertBankStore(bank_dir)            -> open all 48 layer banks lazily
    store.get(layer, expert)             -> dict of torch tensors (CPU)
    store.get_record(layer, expert)      -> raw record bytes
    store.gate_up(layer, expert)         -> (weight[1280,2560], scale[10,20])
    store.down(layer, expert)            -> (weight[2560,640], scale[20,5])
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# FP8 E4M3FN has no numpy dtype; keep raw bytes and reinterpret at the torch
# boundary. These constants are the verified record geometry.
RECORD_SIZE = 4_915_800
GATE_OFF, GATE_SZ = 0, 1_638_400
UP_OFF, UP_SZ = 1_638_400, 1_638_400
DOWN_OFF, DOWN_SZ = 3_276_800, 1_638_400
GATE_SCL_OFF, GATE_SCL_SZ = 4_915_200, 200
UP_SCL_OFF, UP_SCL_SZ = 4_915_400, 200
DOWN_SCL_OFF, DOWN_SCL_SZ = 4_915_600, 200

GATE_SHAPE = (640, 2560)
UP_SHAPE = (640, 2560)
DOWN_SHAPE = (2560, 640)
GATE_SCL_SHAPE = (5, 20)
UP_SCL_SHAPE = (5, 20)
DOWN_SCL_SHAPE = (20, 5)


def _bf16_field(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Reinterpret a raw BF16 (2-byte LE) field as float32 and reshape.

    numpy has no bf16 dtype; widen the 16-bit pattern to the high half of a
    float32 (bf16 is the top 16 bits of fp32) and view as float32.
    """
    if len(raw) % 2 != 0:
        raise ValueError(f"BF16 field has odd byte length {len(raw)}")
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32).reshape(shape)


def _fp8_field(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    """Return raw FP8 (E4M3) bytes reshaped; values stay uint8 until the
    torch boundary reinterprets them as float8_e4m3fn."""
    expected = int(np.prod(shape))
    if len(raw) != expected:
        raise ValueError(f"FP8 field has {len(raw)} bytes, expected {expected}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(shape)


@dataclass
class ExpertRecord:
    gate: np.ndarray      # uint8 (640, 2560)  FP8 E4M3 bytes
    up: np.ndarray        # uint8 (640, 2560)  FP8 E4M3 bytes
    down: np.ndarray      # uint8 (2560, 640)  FP8 E4M3 bytes
    gate_scale: np.ndarray  # float32 (5, 20)  BF16 widened
    up_scale: np.ndarray    # float32 (5, 20)
    down_scale: np.ndarray  # float32 (20, 5)

    def gate_up(self) -> tuple[np.ndarray, np.ndarray]:
        """Concatenate gate and up along the output dim -> (1280, 2560),
        scale (10, 20)."""
        w = np.concatenate([self.gate, self.up], axis=0)
        s = np.concatenate([self.gate_scale, self.up_scale], axis=0)
        return w, s

    def down_proj(self) -> tuple[np.ndarray, np.ndarray]:
        return self.down, self.down_scale


class ExpertBankStore:
    """Lazy, per-record reader over the 48 layer_*.bank files."""

    def __init__(self, bank_dir: str | os.PathLike, layers: int = 48,
                 experts: int = 512, record_size: int = RECORD_SIZE):
        self.bank_dir = Path(bank_dir)
        self.layers = layers
        self.experts = experts
        self.record_size = record_size
        self._handles: dict[int, object] = {}

    def _handle(self, layer: int):
        h = self._handles.get(layer)
        if h is None:
            path = self.bank_dir / f"layer_{layer:03d}.bank"
            if not path.is_file():
                raise FileNotFoundError(f"missing bank: {path}")
            h = open(path, "rb")
            self._handles[layer] = h
        return h

    def get_record(self, layer: int, expert: int) -> bytes:
        if not (0 <= layer < self.layers):
            raise IndexError(f"layer {layer} out of range [0,{self.layers})")
        if not (0 <= expert < self.experts):
            raise IndexError(f"expert {expert} out of range [0,{self.experts})")
        h = self._handle(layer)
        h.seek(expert * self.record_size)
        rec = h.read(self.record_size)
        if len(rec) != self.record_size:
            raise IOError(
                f"short read layer={layer} expert={expert}: "
                f"{len(rec)} != {self.record_size}"
            )
        return rec

    def get(self, layer: int, expert: int) -> ExpertRecord:
        rec = self.get_record(layer, expert)
        return ExpertRecord(
            gate=_fp8_field(rec[GATE_OFF:GATE_OFF + GATE_SZ], GATE_SHAPE),
            up=_fp8_field(rec[UP_OFF:UP_OFF + UP_SZ], UP_SHAPE),
            down=_fp8_field(rec[DOWN_OFF:DOWN_OFF + DOWN_SZ], DOWN_SHAPE),
            gate_scale=_bf16_field(
                rec[GATE_SCL_OFF:GATE_SCL_OFF + GATE_SCL_SZ], GATE_SCL_SHAPE),
            up_scale=_bf16_field(
                rec[UP_SCL_OFF:UP_SCL_OFF + UP_SCL_SZ], UP_SCL_SHAPE),
            down_scale=_bf16_field(
                rec[DOWN_SCL_OFF:DOWN_SCL_OFF + DOWN_SCL_SZ], DOWN_SCL_SHAPE),
        )

    def close(self) -> None:
        for h in self._handles.values():
            try:
                h.close()
            except Exception:
                pass
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_manifest(core_dir: str | os.PathLike) -> dict:
    """Load external_weights.json from the core checkpoint directory."""
    path = Path(core_dir) / "external_weights.json"
    return json.loads(path.read_text(encoding="utf-8"))