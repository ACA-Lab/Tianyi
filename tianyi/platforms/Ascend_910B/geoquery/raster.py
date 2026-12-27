"""Project and composite pinhole Gaussians with the gsplat 1.5.3 tensor ops."""

import torch
import torch.nn.functional as F
from gsplat.cuda import _torch_impl as gs


def fused_ssim(x, y, padding):
    assert padding == "valid" and not y.requires_grad
    half = [
        0.001028380123898387,
        0.0075987582094967365,
        0.036000773310661316,
        0.10936068743467331,
        0.21300552785396576,
    ]
    k = x.new_tensor(half + [0.26601171493530273] + half[::-1])
    fields = torch.stack((x, y, x * x, y * y, x * y)).reshape(-1, 1, *x.shape[-2:])
    fields = F.conv2d(fields, k.view(1, 1, 1, 11))
    a, b, aa, bb, ab = F.conv2d(fields, k.view(1, 1, 11, 1)).chunk(5)
    return (
        ((2 * a * b + 0.01**2) * (2 * (ab - a * b) + 0.03**2))
        / ((a * a + b * b + 0.01**2) * ((aa - a * a) + (bb - b * b) + 0.03**2))
    ).mean()


@torch.no_grad()
def intersections(xy, radii, z, nx, ny):
    # Stable depth then tile ordering preserves Gaussian id order at ties.
    limits = xy.new_tensor([nx, ny])
    lo = torch.minimum(((xy - radii) / 16).floor().clamp_min(0), limits).long()
    hi = torch.minimum(((xy + radii) / 16).ceil().clamp_min(0), limits).long()
    span = hi - lo
    size = (span[:, 0] * span[:, 1]) * (radii > 0).all(-1)
    assert size.dtype == torch.int64
    order = torch.argsort(z, stable=True)
    counts = size[order]
    ids = order.repeat_interleave(counts)
    offset = torch.arange(ids.numel(), device=z.device) - (
        counts.cumsum(0) - counts
    ).repeat_interleave(counts)
    dx = span[ids, 0]
    tiles = lo[ids, 0] + offset % dx + nx * (lo[ids, 1] + offset // dx)
    # Keep 64-bit tile IDs and preserve depth order for equal keys.
    perm = torch.argsort(tiles.cpu(), stable=True).to(tiles.device)
    counts = tiles.new_zeros(nx * ny).scatter_add_(0, tiles, torch.ones_like(tiles))
    return ids[perm], counts


def blend(xy, conic, opacity, features, pixels, ids, mask):
    d = xy[ids][:, :, None, :] - pixels[:, None, :, :]
    x, y = d.unbind(-1)
    a, b, c = conic[ids][:, :, None, :].unbind(-1)
    sigma = 0.5 * (a * x * x + c * y * y) + b * x * y
    alpha = (opacity[ids][:, :, None] * torch.exp(-sigma.clamp_min(0))).clamp_max(0.999)
    alpha = torch.where(
        mask[:, :, None] & (sigma >= 0) & (alpha >= 1 / 255), alpha, 0.0
    )
    after = (1 - alpha).cumprod(1)
    before = torch.cat([torch.ones_like(after[:, :1]), after[:, :-1]], 1)
    use = after > 1e-4
    weights = torch.where(use, alpha * before, 0.0)
    # Use last accepted T even if adjacent samples have equal transmittance.
    T = (1 - torch.where(use, alpha, 0.0)).prod(1)
    # Accumulate each channel in depth order.
    assert weights.dtype == features.dtype == torch.float32
    values = features[ids]
    channels = [
        (weights * values[:, :, k, None]).sum(dim=1, dtype=torch.float32)
        for k in range(values.shape[-1])
    ]
    return torch.stack([*channels, 1 - T], dim=-1)


def draw(xy, conic, opacity, feat, z, radii, w, h):
    nx, ny = (w + 15) // 16, (h + 15) // 16
    ids, counts = intersections(xy, radii, z, nx, ny)
    starts = counts.cumsum(0) - counts
    pix = torch.arange(256, device=z.device)
    grid = torch.stack((pix % 16, pix // 16), -1).float() + 0.5
    out = feat.new_zeros(nx * ny, 256, feat.shape[-1] + 1)
    groups, parts = [], []
    cap = 1
    largest = int(counts.max())
    while cap < largest:
        cap *= 2
    while cap:
        tiles = torch.where((counts > cap // 2) & (counts <= cap))[0]
        rank = torch.arange(cap, device=z.device)
        for idx in tiles.split(max(1, 65536 // cap)):
            if not idx.numel():
                continue
            p = grid[None] + 16 * torch.stack((idx % nx, idx // nx), -1)[:, None, :]
            valid = rank[None] < counts[idx, None]
            indices = ids[torch.where(valid, starts[idx, None] + rank[None], 0)]
            args = xy, conic, opacity, feat, p, indices, valid
            parts.append(
                Blend.apply(*args) if torch.is_grad_enabled() else blend(*args)
            )
            groups.append(idx)
        cap //= 2
    if parts:
        out = out.index_copy(0, torch.cat(groups), torch.cat(parts))
    return (
        out.view(ny, nx, 16, 16, -1)
        .transpose(1, 2)
        .reshape(ny * 16, nx * 16, -1)[:h, :w]
    )


def rasterization(
    means,
    quats,
    scales,
    opacities,
    colors,
    viewmats,
    Ks,
    width,
    height,
    packed,
    absgrad,
    sparse_grad,
    rasterize_mode,
    distributed,
    camera_model,
    sh_degree,
    near_plane,
    far_plane,
    render_mode="RGB",
):
    assert not (packed or absgrad or sparse_grad or distributed)
    assert rasterize_mode == "classic" and camera_model == "pinhole"
    assert render_mode in ("RGB", "RGB+ED")
    cov, _ = gs._quat_scale_to_covar_preci(quats, scales, compute_preci=False)
    pos, cov = gs._world_to_cam(means, cov, viewmats)
    z = pos[..., 2]
    visible = (z >= near_plane) & (z <= far_plane)
    pos = torch.where(visible[..., None], pos, pos.new_tensor([0, 0, 1]))
    xy, cov = gs._persp_proj(pos, cov, Ks, width, height)
    cov = cov + 0.3 * torch.eye(2, device=means.device, dtype=means.dtype)
    a, b, c = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
    det = a * c - b * b
    conic = torch.stack([c, -b, a], -1) / torch.where(det > 0, det, 1.0)[..., None]
    with torch.no_grad():
        extend = (2 * (opacities * 255).clamp_min(1.0).log()).sqrt().clamp_max(3.33)
        r = (extend[:, None] * torch.stack([a, c], -1).sqrt()).ceil()
        keep = visible & (det > 0) & (opacities >= 1 / 255) & ((xy + r) > 0).all(-1)
        keep &= ((xy - r) < xy.new_tensor([width, height])).all(-1)
        radii = torch.where(keep[..., None], r, 0.0).int()
    dirs = (
        means[None] - torch.inverse(viewmats.cpu()).to(viewmats.device)[:, None, :3, 3]
    )
    rgb = (
        gs._spherical_harmonics(sh_degree, dirs, colors.expand(len(z), -1, -1, -1))
        + 0.5
    ).clamp_min(0)
    feat = torch.cat((rgb, z[..., None]), -1) if render_mode == "RGB+ED" else rgb
    buf = torch.stack(
        [
            draw(xy[i], conic[i], opacities, feat[i], z[i], radii[i], width, height)
            for i in range(len(z))
        ]
    )
    alpha = buf[..., -1:]
    image = buf[..., :-1]
    if render_mode == "RGB+ED":
        image = torch.cat((image[..., :3], image[..., 3:] / alpha.clamp_min(1e-10)), -1)
    return (
        image,
        alpha,
        dict(
            width=width,
            height=height,
            n_cameras=len(z),
            means2d=xy,
            radii=radii,
            gaussian_ids=None,
            depths=z,
            conics=conic,
        ),
    )


class Blend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        ctx.save_for_backward(*args)
        return blend(*args)

    @staticmethod
    def backward(ctx, grad):
        args = ctx.saved_tensors
        with torch.enable_grad():
            xs = [x.detach().requires_grad_() for x in args[:4]]
            out = blend(*xs, *args[4:])
            return (*torch.autograd.grad(out, xs, grad), None, None, None)
