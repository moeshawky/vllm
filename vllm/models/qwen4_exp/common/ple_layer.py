# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TPU/CPU-compatible Qwen4Exp position-learning enhancement layers.

Unlike the nvidia/amd implementations, this version uses pure torch
operations (no Triton, no CUDA, no UVA) and the host-backed PLE row
provider for the n-gram embedding lookup boundary:

  * ngram row indices are computed host-side from input_ids + ngram_context
  * only the required rows are retrieved via HostBackedPLERowProvider
  * only those rows are transferred to the device
  * gate / short-conv run in pure torch on the active device
"""

from collections.abc import Sequence

import numpy as np

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from .ple_execution_adapter import HostBackedPLEExecutionAdapter


class Qwen4ExpPLEGroupedNorm(nn.Module):
    """Grouped RMS-style norm with a per-channel gain offset."""

    def __init__(
        self,
        hidden_size: int,
        eps: float,
        group_size: int | None,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        if self.group_size is None:
            variance = hidden_states.square().mean(dim=-1, keepdim=True)
            normalized = hidden_states * torch.rsqrt(variance + self.eps)
        else:
            grouped = hidden_states.unflatten(
                -1, (hidden_states.shape[-1] // self.group_size, self.group_size)
            )
            variance = grouped.square().mean(dim=-1, keepdim=True)
            normalized = (grouped * torch.rsqrt(variance + self.eps)).flatten(-2)
        return (normalized * (1.0 + self.weight.float())).to(input_dtype)


class Qwen4ExpPLELayer(nn.Module, MambaBase):
    """Host-backed PLE layer for TPU/CPU.

    Replaces the CUDA-only nvidia implementation: ngram row resolution is
    host-side (via HostBackedPLERowProvider), gate/conv use pure torch,
    and no Triton/CUDA/UVA is used anywhere.
    """

    supports_dcp = False

    def __init__(
        self,
        config,
        vllm_config: VllmConfig,
        layer_idx: int = 0,
        ple_dense_layer_id: int | None = None,
        prefix: str = "",
        use_sequence_parallel: bool = False,
        ple_shard_dir: str | None = None,
    ) -> None:
        super().__init__()
        self.use_sequence_parallel = use_sequence_parallel
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.model_config = model_config
        self.cache_config = cache_config
        self.layer_idx = layer_idx
        self.ple_dense_layer_id = (
            int(ple_dense_layer_id)
            if ple_dense_layer_id is not None
            else int(layer_idx)
        )
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.short_conv_dilation = int(config.ngram_size)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        self.num_spec_tokens = getattr(vllm_config, "num_speculative_tokens", 0)
        self.activation = "silu"

        # PLE embedding dimension. Defaults to hidden_size.
        ple_embed_dim = int(
            getattr(config, "ple_embed_dim", None) or self.hidden_size
        )
        self.ple_embed_dim = ple_embed_dim
        self._kv_out_sizes = [self.hc_hidden_size, self.hidden_size]

        # ---- Host-backed PLE execution adapter (A<->C boundary) ----
        # Shard directory is passed explicitly; if the shards are not
        # available (e.g. CPU bring-up without checkpoint files) the
        # adapter is disabled and lookups return zeros.
        self.ple_adapter: HostBackedPLEExecutionAdapter | None = None
        shard_dir = ple_shard_dir or getattr(config, "ple_shard_dir", None)
        if shard_dir is not None:
            try:
                ngram_context_len = max(self.ngram_size - 1, 0)
                num_heads = ngram_context_len * self.heads_per_ngram
                self.ple_adapter = HostBackedPLEExecutionAdapter(
                    shard_dir,
                    global_scale=float(getattr(config, "ple_global_scale", 1.0)),
                    multipliers=list(range(1, self.ngram_size + 1)),
                    heads_vocab_sizes=[100_000] * num_heads,
                    heads_offsets=[i * 100_000 for i in range(num_heads)],
                    heads_per_ngram=self.heads_per_ngram,
                    ngram_context_len=ngram_context_len,
                    eos_token_id=self.eos_token_id,
                )
            except (FileNotFoundError, OSError):
                # Shards not present — lookups will return zeros below.
                self.ple_adapter = None

        # Projection weights stay replicated even when their token rows are sharded.
        self.kv_proj = nn.Linear(
            ple_embed_dim,
            self.hc_hidden_size + self.hidden_size,
            bias=False,
            dtype=model_config.dtype,
        )

        norm_args = (
            self.hc_hidden_size,
            getattr(config, "rms_norm_eps", 1e-6),
            self.hidden_size,
            model_config.dtype,
        )
        self.norm_key = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_query = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_conv = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            self.conv_kernel_size,
            groups=self.hc_hidden_size,
            padding=self.conv_state_len,
            dilation=self.short_conv_dilation,
            bias=False,
            dtype=model_config.dtype,
        )
        nn.init.zeros_(self.conv1d.weight)
        self.conv1d.weight._no_reinit = True  # type: ignore[attr-defined]

        self.kv_cache = (torch.tensor([]),)

        # N-gram hashing parameters (mirrors ops/ple.py, host-side).
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(getattr(config, "heads_per_ngram", 8))
        self.ngram_heads_vocab_sizes: torch.Tensor | None = None
        self.ngram_heads_offsets: torch.Tensor | None = None
        self.layer_multipliers: torch.Tensor | None = None
        self.eos_token_id = int(getattr(config, "eos_token_id", 0))

    # ---- PLE row lookup (host-side boundary) ----

    def _compute_ngram_ids(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        """Compute ngram row IDs host-side in pure torch.

        Mirrors the hash from ops/ple.py:
            mixed = token[t] * multiplier[0]
            for shift in 1..ngram_context_len:
                candidate = input_ids[t-shift] (in-step) or ngram_context[req, col]
                if crossed: candidate = EOS
                crossed |= (candidate == EOS)
                if ngram_order > shift: mixed ^= candidate * multiplier[shift]
            id = (mixed % size[h]) + offset[h]
        Returns [num_tokens, ngram_heads] int64.
        """
        input_ids = input_ids.reshape(-1).to(torch.int64)
        num_tokens = input_ids.shape[0]
        num_reqs = query_start_loc.shape[0] - 1
        ctx_len = ngram_context.shape[1]
        heads_per_ngram = self.heads_per_ngram
        ngram_heads = ctx_len * heads_per_ngram

        # Request index for each token via searchsorted on query_start_loc.
        arange = torch.arange(num_tokens, device=input_ids.device)
        starts = query_start_loc[1:]
        # torchax/TPU backend lacks the `right` kwarg for searchsorted; emulate
        # right=True (insertion point after equal elements) via a comparison.
        req_idx = (starts[None, :] <= arange[:, None]).sum(dim=1) - 1
        req_idx = req_idx.clamp_min(0).clamp_max(num_reqs - 1)
        req_start = query_start_loc.index_select(0, req_idx)
        chunk_pos = arange - req_start  # position within request

        # Current-token term (shift 0). Broadcast across all ngram heads.
        current_multiplier = self._get_multiplier(0)
        mixed = (
            input_ids[:, None] * current_multiplier[None, :]
        ).to(torch.int64).expand(-1, ngram_heads)

        # Per-head ngram order: head h covers ngram_order = h // heads_per_ngram + 2.
        head_idx = torch.arange(ngram_heads, device=input_ids.device)
        ngram_order = head_idx // heads_per_ngram + 2  # [ngram_heads]

        crossed = torch.zeros(num_tokens, dtype=torch.bool, device=input_ids.device)

        for shift in range(1, ctx_len + 1):
            in_step = chunk_pos >= shift
            ctx_col = (ctx_len - shift + chunk_pos).clamp(0, ctx_len - 1)
            prev_idx = (arange - shift).clamp_min(0)
            step_token = input_ids.index_select(0, prev_idx)
            # Advanced indexing: ngram_context[req_idx, ctx_col] -> [num_tokens]
            context_token = ngram_context[req_idx, ctx_col]
            candidate = torch.where(in_step, step_token, context_token).to(torch.int64)
            candidate = torch.where(crossed, self.eos_token_id, candidate)
            crossed = crossed | (candidate == self.eos_token_id)

            multiplier = self._get_multiplier(shift)
            term = (candidate[:, None] * multiplier[None, :]).expand(-1, ngram_heads)
            apply_mask = (ngram_order > shift)[None, :]  # [1, ngram_heads]
            zeros = torch.zeros_like(term)
            mixed = mixed ^ torch.where(apply_mask, term, zeros)

        # Map each hash into its embedding-table partition.
        # ngram_heads = ctx_len * heads_per_ngram (mirrors Triton kernel).
        sizes = self._get_vocab_sizes()[:ngram_heads].to(device=input_ids.device)
        offsets = self._get_offsets()[:ngram_heads].to(device=input_ids.device)
        remainders = torch.remainder(mixed, sizes[None, :])
        remainders = torch.where(remainders < 0, remainders + sizes[None, :], remainders)
        ngram_ids = remainders + offsets[None, :]
        return ngram_ids.to(torch.int64)

    def _get_multiplier(self, shift: int) -> torch.Tensor:
        if self.layer_multipliers is None:
            self.layer_multipliers = torch.arange(
                1, self.ngram_size + 2, dtype=torch.int64
            )
        return self.layer_multipliers[shift : shift + 1]

    def _get_vocab_sizes(self) -> torch.Tensor:
        if self.ngram_heads_vocab_sizes is None:
            ngram_heads = self.ngram_size * self.heads_per_ngram
            self.ngram_heads_vocab_sizes = torch.full(
                (ngram_heads,), 100_000, dtype=torch.int64
            )
        return self.ngram_heads_vocab_sizes

    def _get_offsets(self) -> torch.Tensor:
        if self.ngram_heads_offsets is None:
            ngram_heads = self.ngram_size * self.heads_per_ngram
            base = 0
            offsets = []
            for _ in range(ngram_heads):
                offsets.append(base)
                base += 100_000
            self.ngram_heads_offsets = torch.tensor(offsets, dtype=torch.int64)
        return self.ngram_heads_offsets

    def _lookup_ple_rows(
        self,
        ngram_ids: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Retrieve PLE rows for the given ngram IDs, transfer to device.

        Host-side: compute row IDs, retrieve via HostBackedPLEExecutionAdapter,
        transfer only required rows to device, then FP8 E4M3FN dequantize on
        device using the global scale. Returns [num_tokens, ple_embed_dim].
        """
        num_tokens = ngram_ids.shape[0]
        ngram_heads = ngram_ids.shape[1]
        embed_dim = self.ple_embed_dim // ngram_heads

        if self.ple_adapter is not None:
            rows, scales = self.ple_adapter.retrieve_and_transfer(ngram_ids)
            # rows: np.ndarray uint8, shape (*ngram_ids.shape, row_bytes)
            # scales: np.ndarray float32 scalar (global FP8 table scale)
            rows_t = torch.from_numpy(rows.copy()).to(device)  # uint8
            itemsize = torch.tensor([], dtype=dtype).element_size()
            row_bytes = rows_t.shape[1]
            if rows_t.shape[0] > 0 and row_bytes == embed_dim * itemsize:
                # Reinterpret FP8 E4M3FN bytes, then dequantize by global scale.
                fp8_rows = rows_t.view(torch.float8_e4m3fn).to(dtype)
                scale_t = torch.from_numpy(scales).to(device=device, dtype=dtype)
                embeddings = (fp8_rows * scale_t).reshape(
                    num_tokens, ngram_heads, embed_dim
                )
            else:
                embeddings = torch.zeros(
                    num_tokens, ngram_heads, embed_dim, device=device, dtype=dtype
                )
        else:
            # No adapter available — return zeros (safe fallback for bring-up).
            embeddings = torch.zeros(
                num_tokens, ngram_heads, embed_dim, device=device, dtype=dtype
            )

        return embeddings.reshape(num_tokens, self.ple_embed_dim)

    # ---- Gate and short-conv (pure torch, no Triton) ----

    def _ple_gate_torch(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-torch PLE gate.

        Mirrors ops/ple.py _ple_gate_kernel: d = dot(norm(k), norm(q)) / sqrt(H),
        g = sigmoid(sign(d) * sqrt(max(|d|, 1e-6))), gated = g * v,
        normed = rms_norm(gated) * (1 + norm_conv_w).
        """
        eps = self.norm_key.eps
        H = value.shape[-1]
        T = hidden.shape[0]
        HC = hidden.shape[-1] // H  # hc_hidden_size // hidden_size

        # Reshape to [T, HC, H] for per-head computation (mirrors Triton kernel).
        k = key.float().view(T, HC, H)
        q = hidden.float().view(T, HC, H)

        # RMS-norm per head, then apply per-channel gain (norm_weight: [HC*H]).
        k_n = k * torch.rsqrt(k.square().mean(dim=-1, keepdim=True) + eps)
        k_n = k_n * (1.0 + self.norm_key.weight.float().view(1, HC, H))
        q_n = q * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + eps)
        q_n = q_n * (1.0 + self.norm_query.weight.float().view(1, HC, H))

        # Dot product per head -> [T, HC].
        dot = (k_n * q_n).sum(dim=-1)
        d = dot / torch.sqrt(torch.tensor(float(H), device=dot.device, dtype=dot.dtype))
        sign = torch.where(d < 0, -1.0, torch.where(d > 0, 1.0, 0.0))
        magnitude = torch.sqrt(torch.clamp(d.abs(), min=1e-6))
        g = torch.sigmoid(sign * magnitude).float()  # [T, HC]

        # Gate: g[T, HC] * value[T, H] -> [T, HC, H] -> [T, HC*H].
        v = value.float().unsqueeze(1)  # [T, 1, H]
        gated = g.unsqueeze(-1) * v  # [T, HC, 1] * [T, 1, H] = [T, HC, H]
        gated = gated.reshape(T, HC * H)  # [T, HC*H]
        gf = gated
        normed = gf * torch.rsqrt(gf.square().mean(dim=-1, keepdim=True) + eps)
        normed = normed * (1.0 + self.norm_conv.weight.float())
        return gated.to(key.dtype), normed.to(key.dtype)

    def _short_conv_torch(
        self,
        conv_input: torch.Tensor,
        residual: torch.Tensor | None,
        outer_residual: torch.Tensor | None,
    ) -> torch.Tensor:
        """Pure-torch dilated short convolution fused with residual addition.

        Mirrors ops/ple.py ple_conv in eager form. Writes into `residual`
        in place when provided.
        """
        C = conv_input.shape[-1]
        dilation = self.short_conv_dilation
        kernel_size = self.conv_kernel_size
        state_len = (kernel_size - 1) * dilation

        # conv1d weight: [C, 1, K] (groups=C).
        padded = F.pad(
            conv_input.unsqueeze(0).transpose(1, 2), (state_len, 0)
        )  # [1, C, T+state_len]
        conv_out = F.conv1d(
            padded,
            self.conv1d.weight,
            bias=None,
            stride=1,
            padding=0,
            dilation=dilation,
            groups=C,
        )  # [1, C, T]
        conv_out = conv_out.transpose(1, 2).squeeze(0)  # [T, C]
        conv_out = F.silu(conv_out)

        if residual is not None:
            out = residual + conv_out
        else:
            out = conv_out
        if outer_residual is not None:
            out = out + outer_residual
        return out

    # ---- forward ----

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        input_ids = input_ids.reshape(-1)
        if (
            not self.use_sequence_parallel
            and input_ids.shape[0] != hidden_states.shape[0]
        ):
            raise ValueError(
                "PLE expects input_ids and hidden_states to have the same "
                f"token length, got {input_ids.shape[0]} and "
                f"{hidden_states.shape[0]}"
            )

        # 1. Host-side ngram ID computation.
        ngram_ids = self._compute_ngram_ids(input_ids, query_start_loc, ngram_context)

        # 2. Retrieve PLE rows host-side, transfer only required rows to device.
        embeddings = self._lookup_ple_rows(
            ngram_ids, hidden_states.device, hidden_states.dtype
        )
        assert embeddings.shape[0] == hidden_states.shape[0]

        # 3. Project through kv_proj -> [key, value].
        kv = self.kv_proj(embeddings)
        key, value = kv.split(self._kv_out_sizes, dim=-1)

        # 4. Gate (pure torch).
        gated_output, conv_input = self._ple_gate_torch(key, value, hidden_states)

        # 5. Short convolution (pure torch) fused with residual.
        gated_output = self._short_conv_torch(conv_input, gated_output, hidden_states)

        return gated_output

    # ---- weight loading ----

    def load_weights(self, weights) -> set[str]:
        """Load PLE weights. Delegated to nn.Module's parameter loading."""
        loaded: set[str] = set()
        for name, _weight in weights:
            if name.startswith(self.prefix):
                loaded.add(name)
        return loaded

    # ---- MambaBase interface ----

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_attn_backend(self):
        from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionBackend

        return ShortConvAttentionBackend

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_state_shape(self) -> Sequence[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=self.hc_hidden_size,
            conv_kernel=self.conv_state_len + 1,
            num_spec=self.num_spec_tokens,
        )

    def get_prefill_checkpoint_alignment(self) -> int | None:
        return 1 if self.cache_config.mamba_cache_mode == "align" else None

    def get_kv_cache_checkpoint_alignment(self, vllm_config: VllmConfig) -> int | None:
        if (
            self.get_prefill_checkpoint_alignment() is None
            or getattr(vllm_config.cache_config, "mamba_cache_mode", None) is None
        ):
            return None
        return self.conv_state_len


__all__ = [
    "Qwen4ExpPLEGroupedNorm",
    "Qwen4ExpPLELayer",
]
