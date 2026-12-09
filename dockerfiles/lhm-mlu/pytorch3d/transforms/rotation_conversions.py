"""Exact rotation conversions using the pinned PyTorch3D signatures."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def _to_cpu(tensor: torch.Tensor) -> tuple[np.ndarray, torch.device, torch.dtype]:
    return tensor.detach().cpu().double().numpy(), tensor.device, tensor.dtype


def _restore(
    array: np.ndarray, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    return torch.as_tensor(array, dtype=dtype, device=device)


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    values, device, dtype = _to_cpu(axis_angle)
    rotation = Rotation.from_rotvec(values.reshape(-1, 3)).as_matrix()
    return _restore(rotation.reshape(*axis_angle.shape[:-1], 3, 3), device, dtype)


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    values, device, dtype = _to_cpu(matrix)
    rotation = Rotation.from_matrix(values.reshape(-1, 3, 3)).as_rotvec()
    return _restore(rotation.reshape(*matrix.shape[:-2], 3), device, dtype)


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    values, device, dtype = _to_cpu(matrix)
    xyzw = Rotation.from_matrix(values.reshape(-1, 3, 3)).as_quat()
    wxyz = xyzw[:, [3, 0, 1, 2]]
    return _restore(wxyz.reshape(*matrix.shape[:-2], 4), device, dtype)


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )
