import torch


def _check(rows, width):
    if (
        rows.device.type not in ("cpu", "mlu")
        or rows.dtype != torch.float32
        or rows.ndim != 2
        or rows.shape[1] != width
        or not 0 < rows.shape[0] <= 2**31 - 1
        or not rows.is_contiguous()
        or rows.requires_grad
    ):
        raise ValueError(
            f"Expected nonempty contiguous inference FP32 rows of width {width}, on CPU or MLU"
        )


def _check_pair(left, right, width):
    _check(left, 7)
    _check(right, width)
    if left.shape[0] != right.shape[0] or left.device != right.device:
        raise ValueError("Expected equal row count and one shared device")


def _normalize(q):
    x, y, z, w = q.unbind(1)
    # Eigen's pinned CPU Packet4f predux groups (x,z) and (y,w).
    norm2 = ((x * x + z * z) + (y * y + w * w)).unsqueeze(1)
    valid = norm2 > 0
    safe_norm2 = torch.where(valid, norm2, 1.0)
    return torch.where(valid, q / torch.sqrt(safe_norm2), q)


def _cross(left, right):
    x, y, z = left.unbind(1)
    a, b, c = right.unbind(1)
    return torch.stack((y * c - z * b, z * a - x * c, x * b - y * a), dim=1)


def _rotate(q, point):
    vector = q[:, :3]
    uv = _cross(vector, point)
    uv = uv + uv
    return (point + q[:, 3:] * uv) + _cross(vector, uv)


def _product(q, r):
    x, y, z, w = q.unbind(1)
    a, b, c, d = r.unbind(1)
    # Same per-lane mul/sub/add grouping as the pinned CPU Eigen
    # Quaternion<float> SIMD specialization, with no fused multiply-add.
    return torch.stack(
        (
            (x * d - z * b) + (y * c + w * a),
            (y * d - x * c) + (z * a + w * b),
            (z * d - y * a) + (x * b + w * c),
            (w * d - x * a) + -(z * c + y * b),
        ),
        dim=1,
    )


@torch.no_grad()
def inv(poses):
    _check(poses, 7)
    q = _normalize(poses[:, 3:])
    q_inv = _normalize(torch.cat((-q[:, :3], q[:, 3:]), dim=1))
    translation = -_rotate(q_inv, poses[:, :3])
    return torch.cat((translation, q_inv), dim=1)


@torch.no_grad()
def mul(left, right):
    _check_pair(left, right, 7)
    q = _normalize(left[:, 3:])
    r = _normalize(right[:, 3:])
    translation = left[:, :3] + _rotate(q, right[:, :3])
    return torch.cat((translation, _normalize(_product(q, r))), dim=1)


@torch.no_grad()
def act4(poses, points):
    _check_pair(poses, points, 4)
    q = _normalize(poses[:, 3:])
    w = points[:, 3:]
    xyz = _rotate(q, points[:, :3]) + poses[:, :3] * w
    return torch.cat((xyz, w), dim=1)
