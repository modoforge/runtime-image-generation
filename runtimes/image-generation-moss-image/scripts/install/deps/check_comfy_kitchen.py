"""Verify comfy-kitchen CUDA backend availability on local CUDA installations."""

import sys

import comfy_kitchen as ck
import torch


def main() -> int:
    cuda = torch.version.cuda or "none"
    backends = ck.list_backends()
    summary = {
        name: bool(state["available"]) if isinstance(state, dict) else bool(state)
        for name, state in backends.items()
    }
    print(f"torch {torch.__version__} (cuda {cuda}); comfy-kitchen backends: {summary}")
    if not summary.get("cuda"):
        reason = (
            backends["cuda"].get("unavailable_reason")
            if isinstance(backends.get("cuda"), dict)
            else None
        )
        print(
            f"comfy-kitchen CUDA backend is not available ({reason}); quantized components would run on eager kernels",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
