"""Keep the Self-Forcing VACE graph on the original MLU sampling path."""

import warnings

import torch
from torch.nn import functional as F


def solve_coefficients(matrix, rhs):
    if matrix.device.type != "mlu" or matrix.shape[0] > 3:
        return torch.linalg.solve(matrix, rhs)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message=r"The operator .* is not currently supported on the MLU backend.*",
        )
        try:
            return torch.linalg.solve(matrix, rhs)
        except NotImplementedError:
            pass
        except (RuntimeError, UserWarning) as error:
            if not any(
                marker in str(error).lower()
                for marker in ("not support", "not implemented", "linalg.solve")
            ):
                raise
    return torch.linalg.solve(matrix.cpu(), rhs.cpu()).to(matrix.device)


def enable_reflection_pad():
    original = F.pad

    def pad(input, pad, mode="constant", value=None):
        if (
            input.device.type != "mlu"
            or input.ndim != 5
            or mode != "reflect"
            or len(pad) not in (2, 4, 6)
            or value is not None
        ):
            return original(input, pad, mode, value)
        for axis, (left, right) in enumerate(zip(pad[::2], pad[1::2], strict=True), 1):
            dim = -axis
            size = input.size(dim)
            if not (0 <= left < size and 0 <= right < size):
                raise ValueError(
                    f"Invalid reflection padding {(left, right)} for size {size}"
                )
            if left or right:
                edges = []
                if left:
                    edges.append(input.narrow(dim, 1, left).flip((dim,)))
                edges.append(input)
                if right:
                    edges.append(
                        input.narrow(dim, size - right - 1, right).flip((dim,))
                    )
                input = torch.cat(edges, dim=dim)
        return input

    F.pad = pad
