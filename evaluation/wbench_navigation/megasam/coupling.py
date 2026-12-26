import torch
from motion_project import HEIGHT, WIDTH, edge_jacobian, relative_pose, rotate, validate


def coupling(poses, disps, intrinsics, target, weight, ii, jj):
    validate(poses, disps, intrinsics, target, weight, ii, jj)
    e = ii.numel()
    stereo = (ii == jj).unsqueeze(-1)
    source = poses.index_select(0, ii).transpose(0, 1).unsqueeze(-1)
    dest = poses.index_select(0, jj).transpose(0, 1).unsqueeze(-1)
    t, q = relative_pose(source, dest, stereo)
    tx, ty, tz = t
    fx, fy, cx, cy = intrinsics.unbind()
    pixel = torch.arange(HEIGHT * WIDTH, dtype=torch.int64, device=poses.device)
    u = pixel.remainder(WIDTH).to(torch.float32)
    v = torch.div(pixel, WIDTH, rounding_mode="floor").to(torch.float32)
    h = disps.index_select(0, ii).reshape(e, -1)
    ray = ((u - cx) / fx, (v - cy) / fy, torch.ones_like(h))
    x, y, z = (r + h * s for r, s in zip(rotate(q, ray), t, strict=True))
    depth_valid = ~(z < 0.25)
    zero = torch.zeros_like(z)
    d = torch.where(depth_valid, torch.ones_like(z) / z, zero)
    d2 = d * d
    target = target.reshape(e, 2, -1)
    weight = weight.reshape(e, 2, -1)
    scaled = weight / torch.full_like(weight, 1000.0)
    before_u = torch.where(depth_valid, scaled[:, 0], zero)
    before_v = torch.where(depth_valid, scaled[:, 1], zero)

    ru = target[:, 0] - (fx * d * x + cx)
    jzu = fx * (tx * d - tz * (x * d2))
    c_u = before_u * jzu * jzu
    w_u = before_u * ru * jzu
    after_u = torch.where(stereo, zero, before_u)
    ju = edge_jacobian(
        t,
        q,
        (
            fx * (h * d),
            fx * zero,
            fx * (-x * h * d2),
            fx * (-x * y * d2),
            fx * (1 + x * x * d2),
            fx * (-y * d),
        ),
    )
    e_u = (after_u * jzu).unsqueeze(-1) * ju

    rv = target[:, 1] - (fy * d * y + cy)
    jzv = fy * (ty * d - tz * (y * d2))
    c_v = before_v * jzv * jzv
    w_v = before_v * rv * jzv
    after_v = torch.where(stereo, zero, before_v)
    jv = edge_jacobian(
        t,
        q,
        (
            fy * zero,
            fy * (h * d),
            fy * (-y * h * d2),
            fy * (-1 - y * y * d2),
            fy * (x * y * d2),
            fy * (x * d),
        ),
    )
    e_v = (after_v * jzv).unsqueeze(-1) * jv

    e_terms = e_u + e_v
    result = {
        "Eii": e_terms[:, :, :6].transpose(1, 2).contiguous(),
        "Eij": e_terms[:, :, 6:].transpose(1, 2).contiguous(),
        "Cii": c_u + c_v,
        "wi": w_u + w_v,
    }

    return result
