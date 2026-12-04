"""Runtime-local CUDA device policy for MOSS-Image."""

from __future__ import annotations

from modoforge_runtime_common.device import resolve_device as resolve_common_device

from modoforge_image_generation_moss_image_runtime.errors import InvalidArgumentError

SUPPORTED_DEVICES = frozenset({"cuda"})


def resolve_device(requested: str | None) -> str:
    try:
        return resolve_common_device(requested, SUPPORTED_DEVICES)
    except ValueError as exc:
        raise InvalidArgumentError(
            "MOSS-Image requires a CUDA device",
            reason="unsupported_device",
        ) from exc
    except RuntimeError as exc:
        raise InvalidArgumentError(str(exc), reason="device_unavailable") from exc


__all__ = ["SUPPORTED_DEVICES", "resolve_device"]
