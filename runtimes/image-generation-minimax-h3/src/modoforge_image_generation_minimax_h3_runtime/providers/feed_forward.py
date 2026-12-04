"""The feed-forward of a MiniMax-H3-Image transformer block, run a block of rows at a time.

Imported lazily by the weight loaders.
"""

from __future__ import annotations

import torch
from torch import nn

# Rows per call: one call's projection output stays under 0.25 GiB and the kernels run as fast as on the whole.
FEED_FORWARD_ROWS = 4096


class RowFeedForward(nn.Module):
    """A diffusers ``FeedForward``, whose ``net`` it takes over, applied to the sequence in row blocks.

    The SwiGLU projection is ``2 * ffn_dim`` wide, over five times the stream. Run on the whole
    sequence, its output and what derives from it (the gate product, a LoRA branch) are the
    largest tensors of the denoise phase. Rows are independent, and on 2-D row blocks the
    quantized kernels return what they return for the whole sequence.
    """

    def __init__(self, feed_forward: nn.Module) -> None:
        super().__init__()
        self.net = feed_forward.net

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        rows = hidden_states.flatten(0, -2)
        return torch.cat([self._project(part) for part in rows.split(FEED_FORWARD_ROWS)]).unflatten(
            0, hidden_states.shape[:-1],
        )

    def _project(self, rows: torch.Tensor) -> torch.Tensor:
        for module in self.net:
            rows = module(rows)
        return rows


__all__ = ["FEED_FORWARD_ROWS", "RowFeedForward"]
