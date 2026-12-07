"""Tensor checks shared by the dense forward operators."""

from enum import IntEnum

ALPHA_THRESHOLD = 1.0 / 255.0


class CameraModelType(IntEnum):
    PINHOLE = 0


def check_tensors(reference, entries):
    if reference.device.type not in ("cpu", "mlu"):
        raise ValueError(f"Unsupported device {reference.device}")
    for name, value, dtype, shape in entries:
        if (
            value is None
            or value.device != reference.device
            or value.dtype != dtype
            or value.shape != shape
        ):
            raise ValueError(
                f"{name} must have shape {shape}, dtype {dtype}, device {reference.device}"
            )
