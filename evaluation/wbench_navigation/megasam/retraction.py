import torch

# Each float below is the largest binary32 value below the CUDA double literal.
# <= for theta_sq and > for theta reproduce C++'s comparison after float promotion.
THETA_SQ_FLOOR = 9.99999993922529e-9
THETA_FLOOR = 9.999999747378752e-5


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y * w - z * v, z * u - x * w, x * v - y * u)


def rotate(q, t):
    uv = tuple(2.0 * x for x in cross(q[:3], t))
    return tuple(
        a + q[3] * b + c for a, b, c in zip(t, uv, cross(q[:3], uv), strict=True)
    )


def exp_se3(dx, observer):
    tx, ty, tz, x, y, z = dx.unbind(1)
    tau = (tx, ty, tz)
    phi = (x, y, z)
    theta_sq_so3 = x * x + y * y + z * z
    theta4 = theta_sq_so3 * theta_sq_so3
    theta_so3 = torch.sqrt(theta_sq_so3)
    small = theta_sq_so3 <= THETA_SQ_FLOOR
    # On the small branch the original double-literal polynomials round
    # exactly to 0.5 and 1.0. FP32 evaluation has the same final values.
    imag_small = 0.5 - (1.0 / 48.0) * theta_sq_so3 + (1.0 / 3840.0) * theta4
    real_small = 1.0 - (1.0 / 8.0) * theta_sq_so3 + (1.0 / 384.0) * theta4
    half_theta = 0.5 * theta_so3
    sin_half, cos_half = torch.sin(half_theta), torch.cos(half_theta)
    imag = torch.where(small, imag_small, sin_half / torch.where(small, 1.0, theta_so3))
    real = torch.where(small, real_small, cos_half)
    q = (imag * x, imag * y, imag * z, real)

    theta_sq = x * x + y * y + z * z
    theta = torch.sqrt(theta_sq)
    translate = theta > THETA_FLOOR
    cos_theta, sin_theta = torch.cos(theta), torch.sin(theta)
    a = (1 - cos_theta) / torch.where(translate, theta_sq, 1.0)
    b = (theta - sin_theta) / torch.where(translate, theta * theta_sq, 1.0)
    first_cross = cross(phi, tau)
    second_cross = cross(phi, first_cross)
    t = tuple(
        torch.where(translate, base + a * u + b * v, base)
        for base, u, v in zip(tau, first_cross, second_cross, strict=True)
    )
    if observer is not None:
        observer.update(
            theta_sq_so3=theta_sq_so3,
            theta_so3=theta_so3,
            sin_half=sin_half,
            cos_half=cos_half,
            theta_sq=theta_sq,
            theta=theta,
            small=small,
            translate=translate,
            cos_theta=cos_theta,
            sin_theta=sin_theta,
            a=a,
            b=b,
        )
    return t, q


def retraction_(poses, dx, t0, t1, observer=None):
    """Update only the supplied pose window. Inputs are independent FP32 storages."""
    if (
        type(t0) is not int
        or type(t1) is not int
        or poses.ndim != 2
        or poses.shape[1] != 7
        or not 0 <= t0 < t1 <= poses.shape[0]
        or tuple(dx.shape) != (t1 - t0, 6)
        or poses.dtype != torch.float32
        or dx.dtype != torch.float32
        or poses.device != dx.device
        or poses.device.type not in ("cpu", "mlu")
        or not poses.is_contiguous()
        or not dx.is_contiguous()
        or poses.requires_grad
        or dx.requires_grad
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled(poses.device.type)
        or poses.untyped_storage().data_ptr() == dx.untyped_storage().data_ptr()
    ):
        raise ValueError("FP32 pose retraction tensor/window contract differs")
    t_delta, q_delta = exp_se3(dx, observer)
    a, b, c, d = q_delta
    tx, ty, tz, x, y, z, w = poses[t0:t1].unbind(1)
    t = tuple(
        u + v for u, v in zip(rotate(q_delta, (tx, ty, tz)), t_delta, strict=True)
    )
    q = (
        d * x + a * w + b * z - c * y,
        d * y + b * w + c * x - a * z,
        d * z + c * w + a * y - b * x,
        d * w - a * x - b * y - c * z,
    )
    poses[t0:t1].copy_(torch.stack((*t, *q), dim=1))
    return poses
