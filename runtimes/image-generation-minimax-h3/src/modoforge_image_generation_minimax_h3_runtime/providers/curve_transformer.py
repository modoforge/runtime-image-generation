"""The diffusers transformer forms this runtime runs MiniMax-H3-Image checkpoints on.

``transformer_class`` is diffusers' ``MiniMaxH3ImageTransformer2DModel`` with PEFT's adapter
API, which the upstream class does not carry. ``curve_transformer_class`` is the form of
Comfy-Org's pruned checkpoints: the 2688-dim ``silu(time_embedder(t))`` curve becomes a
sampled low-rank table, every AdaLN projection is pre-composed with its basis, and the
per-step output heads after the first are stored as offsets from the first. Weights are
mapped in by ``providers/weights.py``. Imported lazily by the weight loaders.
"""

from __future__ import annotations

from functools import cache
from typing import Any


@cache
def transformer_class() -> type:
    """Return ``AdapterMiniMaxH3ImageTransformer2DModel`` built on the installed diffusers."""
    from diffusers import MiniMaxH3ImageTransformer2DModel
    from diffusers.loaders import PeftAdapterMixin

    class AdapterMiniMaxH3ImageTransformer2DModel(MiniMaxH3ImageTransformer2DModel, PeftAdapterMixin):
        """MiniMax-H3-Image transformer that takes LoRA adapters."""

    return AdapterMiniMaxH3ImageTransformer2DModel


@cache
def curve_transformer_class() -> type:
    """Return ``CurveMiniMaxH3ImageTransformer2DModel`` built on the installed diffusers."""
    import torch
    import torch.nn as nn
    from diffusers.configuration_utils import register_to_config
    from diffusers.models.modeling_utils import get_parameter_dtype
    from diffusers.models.transformers.transformer_minimax_h3_image import (
        MINIMAX_H3_MODALITY_NUM,
        MiniMaxH3ImageAdaLayerNormModulation,
        MiniMaxH3ImageAdaLayerNormOut,
    )

    adapter_transformer = transformer_class()

    class CurveTimeEmbedder(nn.Module):
        """Replaces ``time_proj`` + ``time_embedder`` with table interpolation over ``t``."""

        def __init__(self, grid: int, rank: int) -> None:
            super().__init__()
            self.table = nn.Parameter(torch.zeros(grid, rank, dtype=torch.float32), requires_grad=False)

        def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
            grid = self.table.shape[0]
            position = timesteps.to(self.table.dtype).clamp(0.0, 1.0) * (grid - 1)
            lower = position.floor().long()
            upper = (lower + 1).clamp(max=grid - 1)
            weight = (position - lower.to(position.dtype)).unsqueeze(-1)
            return (1.0 - weight) * self.table[lower] + weight * self.table[upper]

    class CurveAdaLayerNormModulation(MiniMaxH3ImageAdaLayerNormModulation):
        """AdaLN projection pre-composed with the basis: consumes curve coordinates, no SiLU.

        The projection runs in float32; the block receives its result in ``stack_dtype``, the
        dtype of the stream it modulates, as it does from the original full-width projection.
        """

        def __init__(self, rank: int, hidden_size: int, stack_dtype: torch.dtype) -> None:
            nn.Module.__init__(self)
            self.hidden_size = hidden_size
            self.stack_dtype = stack_dtype
            self.linear = nn.Linear(rank, 6 * hidden_size * MINIMAX_H3_MODALITY_NUM, bias=True)

        def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
            temb = self.linear(temb.to(get_parameter_dtype(self.linear))).to(self.stack_dtype)
            temb = temb.view(-1, 6 * self.hidden_size)
            return temb.chunk(6, dim=-1)

    class CurveAdaLayerNormOut(MiniMaxH3ImageAdaLayerNormOut):
        def __init__(self, hidden_size: int, rank: int, eps: float) -> None:
            nn.Module.__init__(self)
            self.norm = nn.RMSNorm(hidden_size, eps=eps)
            self.linear = nn.Linear(rank, 2 * hidden_size, bias=True)

        def forward(
            self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor,
        ) -> torch.Tensor:
            shift, scale = self.linear(temb.to(get_parameter_dtype(self.linear))).chunk(2, dim=-1)
            hidden_states = self.norm(hidden_states)
            return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
                0, timestep_indices
            )

    class OffsetHead(nn.Linear):
        """An output head the checkpoint stores as its offset from the first step's head."""

        def __init__(self, first: nn.Linear) -> None:
            super().__init__(first.in_features, first.out_features, bias=True)
            # Held in a tuple so the first head's parameters keep their own names only.
            self._first = (first,)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            first = self._first[0]
            return nn.functional.linear(hidden_states, first.weight + self.weight, first.bias + self.bias)

    class CurveMiniMaxH3ImageTransformer2DModel(adapter_transformer):
        """MiniMax-H3-Image transformer whose timestep path is a sampled low-rank curve.

        ``stack_dtype`` is the dtype its block stack is cast to.
        """

        # The composed AdaLN projections absorb the curve basis, whose coordinates span many
        # decades; keep them in float32 with the time embedder they replace instead of the
        # bf16 the original full-width AdaLN used.
        _keep_in_fp32_modules = [*adapter_transformer._keep_in_fp32_modules, "adaln_proj", "norm_out"]
        ignore_for_config = ["stack_dtype"]

        @register_to_config
        def __init__(
            self,
            num_attention_heads: int = 56,
            attention_head_dim: int = 128,
            hidden_size: int = 5376,
            num_layers: int = 50,
            num_refiner_layers: int = 2,
            ffn_dim: int = 14336,
            in_channels: int = 24,
            patch_size: tuple[int, int, int] = (1, 2, 2),
            text_dim: int = 5120,
            freq_dim: int = 256,
            time_embed_hidden_dim: int = 5376,
            time_embed_dim: int = 2688,
            rope_freq_dim: int = 16,
            rope_theta: float = 10000.0,
            norm_eps: float = 1e-5,
            qk_norm_eps: float = 1e-5,
            final_norm_eps: float = 1e-5,
            num_pdd_heads: int = 6,
            adaln_curve: dict[str, Any] | None = None,
            *,
            stack_dtype: torch.dtype,
        ) -> None:
            super().__init__(
                num_attention_heads=num_attention_heads,
                attention_head_dim=attention_head_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                num_refiner_layers=num_refiner_layers,
                ffn_dim=ffn_dim,
                in_channels=in_channels,
                patch_size=patch_size,
                text_dim=text_dim,
                freq_dim=freq_dim,
                time_embed_hidden_dim=time_embed_hidden_dim,
                time_embed_dim=time_embed_dim,
                rope_freq_dim=rope_freq_dim,
                rope_theta=rope_theta,
                norm_eps=norm_eps,
                qk_norm_eps=qk_norm_eps,
                final_norm_eps=final_norm_eps,
                num_pdd_heads=num_pdd_heads,
            )
            if not adaln_curve:
                raise ValueError("CurveMiniMaxH3ImageTransformer2DModel requires an adaln_curve config")
            rank = int(adaln_curve["rank"])
            grid = int(adaln_curve["grid"])
            self.time_proj = nn.Identity()
            self.time_embedder = CurveTimeEmbedder(grid, rank)
            for block in self.transformer_blocks:
                block.adaln_proj = CurveAdaLayerNormModulation(rank, hidden_size, stack_dtype)
            self.norm_out = CurveAdaLayerNormOut(hidden_size, rank, final_norm_eps)
            first = self.pdd_proj_out[0]
            self.pdd_proj_out = nn.ModuleList([first, *(OffsetHead(first) for _ in range(num_pdd_heads - 1))])

    return CurveMiniMaxH3ImageTransformer2DModel


__all__ = ["curve_transformer_class", "transformer_class"]
