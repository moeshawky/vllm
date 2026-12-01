"""Inexpensive CPU-side tests for the external expert-bank reader.

Runs against the REAL artifacts (no mocks). Verifies:
  - manifest geometry matches the reader constants
  - a real record (layer_007 expert 42, the validation spot-check) decodes
    to the expected shapes / dtypes / scale counts
  - gate/up concatenation and down layout are correct
  - per-record retrieval is independent (two experts differ)
  - all 48 layer banks are present and the first record of each decodes

No accelerator is touched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from .qwen4_exp_external_banks import (  # noqa: E402
    ExpertBankStore, load_manifest,
    GATE_SHAPE, UP_SHAPE, DOWN_SHAPE, GATE_SCL_SHAPE, DOWN_SCL_SHAPE,
    RECORD_SIZE,
)

CORE = "/kaggle/input/models/mohamedshawky4340/qwen38-flash-next-fp8-core/pytorch/transformers/1"
BANKS = "/kaggle/input/datasets/mohamedshawky4340/qwen38-flash-next-expert-banks"


def test_manifest_geometry():
    m = load_manifest(CORE)
    fmt = m["expert_bank_format"]
    assert fmt["record_size_bytes"] == RECORD_SIZE, fmt["record_size_bytes"]
    assert fmt["experts_per_bank"] == 512
    assert fmt["layers"] == 48
    offs = {f["name"]: (f["offset"], f["size"]) for f in fmt["fields"]}
    assert offs["gate_proj.weight"] == (0, 1_638_400)
    assert offs["up_proj.weight"] == (1_638_400, 1_638_400)
    assert offs["down_proj.weight"] == (3_276_800, 1_638_400)
    assert offs["gate_proj.weight_scale_inv"][1] == 200
    assert offs["down_proj.weight_scale_inv"][1] == 200
    print("[OK] manifest geometry matches reader constants")


def test_real_record_shapes():
    with ExpertBankStore(BANKS) as store:
        rec = store.get(7, 42)  # validation_report spot-check
        assert rec.gate.shape == GATE_SHAPE, rec.gate.shape
        assert rec.up.shape == UP_SHAPE
        assert rec.down.shape == DOWN_SHAPE
        assert rec.gate.dtype == np.uint8
        assert rec.gate_scale.shape == GATE_SCL_SHAPE
        assert rec.down_scale.shape == DOWN_SCL_SHAPE
        # BF16 scales are finite and positive (sensible quantization scales)
        for s in (rec.gate_scale, rec.up_scale, rec.down_scale):
            assert np.all(np.isfinite(s)) and np.all(s > 0), s
        w, s = rec.gate_up()
        assert w.shape == (1280, 2560), w.shape
        assert s.shape == (10, 20), s.shape
        print("[OK] real record layer_007/expert_042 decodes to expected "
              "shapes+dtypes; gate_up (1280,2560)+(10,20); down (2560,640)+(20,5)")


def test_record_independence():
    with ExpertBankStore(BANKS) as store:
        a = store.get_record(0, 0)
        b = store.get_record(0, 1)
        assert a != b, "two experts returned identical bytes"
        # same expert read twice is stable
        a2 = store.get_record(0, 0)
        assert a == a2
        print("[OK] per-record retrieval is independent and stable")


def test_all_layers_present():
    missing = []
    with ExpertBankStore(BANKS) as store:
        for layer in range(48):
            try:
                rec = store.get(layer, 0)
                assert rec.gate.shape == GATE_SHAPE
            except Exception as exc:  # noqa: BLE001
                missing.append((layer, repr(exc)))
    assert not missing, f"layers failed: {missing[:5]}"
    print("[OK] all 48 layer banks present; first record of each decodes")


if __name__ == "__main__":
    test_manifest_geometry()
    test_real_record_shapes()
    test_record_independence()
    test_all_layers_present()
    print("\nALL EXTERNAL-BANK READER TESTS PASSED")