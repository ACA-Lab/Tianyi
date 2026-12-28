"""CPU DROID inference operators for monocular MegaSAM, camera model 2."""

import ctypes

import torch
from lietorch import SE3

_corr = ctypes.CDLL("/opt/tianyi/wbench/correlation.so").correlation
_corr.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 8
_corr.restype = None


def correlate(a, b, coords, r, hh, ww, channels):
    n, s, h, w, two = coords.shape
    if two != 2 or r < 0 or any(t.device.type != "cpu" for t in (a, b, coords)):
        raise ValueError("DROID correlation expects CPU inputs and (x, y) coordinates")
    if channels:
        if a.shape != (n, h, w, channels) or b.shape != (n, hh, ww, channels):
            raise ValueError("Incompatible feature maps for local correlation")
    elif a.shape != (n, h, w, hh, ww):
        raise ValueError("Correlation volume does not match the coordinate grid")
    a = a.contiguous().float()
    b = b.contiguous().float()
    coords = coords.contiguous().float()
    out = torch.zeros((n, s, 2 * r + 1, 2 * r + 1, h, w), dtype=torch.float)
    _corr(
        a.data_ptr(),
        b.data_ptr(),
        coords.data_ptr(),
        out.data_ptr(),
        n,
        h,
        w,
        hh,
        ww,
        channels,
        s,
        r,
    )
    return out


def corr_index_forward(volume, coords, r):
    x = correlate(
        volume,
        torch.empty(0),
        coords.permute(0, 2, 3, 1)[:, None],
        r,
        *volume.shape[-2:],
        0,
    )
    return (x[:, 0].to(volume.dtype),)


def altcorr_forward(a, b, coords, r):
    return (correlate(a, b, coords, r, *b.shape[1:]),)


def points(disps, ii, intrinsics):
    h, w = disps.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    fx, fy, cx, cy = intrinsics
    z = torch.ones_like(x)
    rays = torch.stack([(x - cx) / fx, (y - cy) / fy, z], -1)
    return torch.cat([rays.expand(len(ii), -1, -1, -1), disps[ii, ..., None]], -1), x, y


@torch.autocast("cpu", enabled=False)
def frame_distance(poses, disps, intrinsics, ii, jj, beta, model_id):
    if model_id != 2:
        raise ValueError("WBench uses the single-focal-length camera model")
    if len(ii) > 96:
        return torch.cat(
            [
                frame_distance(poses, disps, intrinsics, a, b, beta, model_id)
                for a, b in zip(ii.split(96), jj.split(96))
            ]
        )
    X, x, y = points(disps, ii, intrinsics)
    g = SE3(poses[jj]) * SE3(poses[ii]).inv()
    fx, fy, cx, cy = intrinsics

    def calc(v):
        z = v[..., 2]
        valid = z > 0.25
        dist = torch.sqrt(
            (fx * (v[..., 0] / z) + cx - x).square()
            + (fy * (v[..., 1] / z) + cy - y).square()
        )
        return torch.where(valid, dist, 0.0).sum((1, 2)), valid.sum((1, 2))

    a, m = calc(g[:, None, None] * X)
    b, n = calc(X[..., :3] + g.data[:, None, None, :3] * X[..., 3:])
    total = m * beta + n * (1.0 - beta)
    return torch.where(
        total < 0.75 * x.numel(), 1000.0, (beta * a + (1.0 - beta) * b) / total
    )


def linearize(poses, disps, K, targets, weights, ii, jj):
    """Linearize reprojection errors with fixed intrinsics."""
    if (ii == jj).any():
        raise ValueError("Monocular edges must join distinct frames")
    X, _, _ = points(disps, ii, K)
    g = SE3(poses[jj]) * SE3(poses[ii]).inv()
    x, y, z, h = (g[:, None, None] * X).unbind(-1)
    a, b, c = g.data[:, None, None, :3].unbind(-1)
    fx, fy, cx, cy = K
    valid = z >= 0.25
    d = torch.where(valid, 1.0 / z, 0.0)
    d2 = d * d
    zero = torch.zeros_like(d)
    Ju = fx * torch.stack(
        [h * d, zero, -x * h * d2, -x * y * d2, 1 + x * x * d2, -y * d], -1
    )
    Jv = fy * torch.stack(
        [zero, h * d, -y * h * d2, -1 - y * y * d2, x * y * d2, x * d], -1
    )
    Jj = torch.stack([Ju, Jv], 3)
    Ji = -g[:, None, None, None].adjT(Jj)
    Jz = torch.stack([fx * (a * d - c * x * d2), fy * (b * d - c * y * d2)], -1)
    r = targets.permute(0, 2, 3, 1) - torch.stack(
        [fx * d * x + cx, fy * d * y + cy], -1
    )
    w = 0.001 * (weights.permute(0, 2, 3, 1) * valid[..., None])
    J = torch.cat([Ji, Jj], -1).reshape(len(ii), -1, 12)
    wJ = (w.reshape(len(ii), -1, 1) * J).transpose(1, 2)
    H = wJ @ J
    Hs = H.view(len(ii), 2, 6, 2, 6).permute(1, 3, 0, 2, 4).reshape(4, len(ii), 6, 6)
    vs = (wJ @ r.reshape(len(ii), -1, 1)).reshape(len(ii), 2, 6).transpose(0, 1)
    E = (wJ.reshape(len(ii), 12, -1, 2) * Jz.reshape(len(ii), 1, -1, 2)).sum(-1)
    return (
        Hs,
        vs,
        E[:, :6],
        E[:, 6:],
        (w * Jz * Jz).sum(-1).flatten(1),
        (w * r * Jz).sum(-1).flatten(1),
    )


def gather(x, src, size):
    return x.new_zeros((size, *x.shape[1:])).index_add_(0, src, x)


@torch.autocast("cpu", enabled=False)
def ba(
    poses,
    disps,
    K,
    sensor,
    target,
    weight,
    eta,
    ii,
    jj,
    calib,
    cp,
    cd,
    q,
    Hs,
    vs,
    Eii,
    Eij,
    Cii,
    wi,
    t0,
    t1,
    iters,
    model_id,
    lm,
    ep,
    motion_only,
    opt,
    alpha,
):
    if model_id != 2:
        raise ValueError("WBench uses the single-focal-length camera model")
    t0, t1 = int(t0), int(t1)
    n = t1 - t0
    dim = n * 6 + int(opt)
    ts = torch.arange(t0, t1)
    kx, kk = torch.unique(torch.cat([ts, ii]), return_inverse=True)
    kk = kk[n:]
    p = torch.cat([ii, jj]) - t0
    r = torch.cat([ii, ii, jj, jj]) - t0
    c = torch.cat([ii, jj, ii, jj]) - t0
    mask = (r >= 0) & (r < n) & (c >= 0) & (c < n)
    ok = (p >= 0) & (p < n)
    nz = disps.shape[-2] * disps.shape[-1]
    for _ in range(iters):
        if not opt:
            Hs, vs, Eii, Eij, Cii, wi = linearize(
                poses, disps, K, target, weight, ii, jj
            )
        H = torch.zeros((dim, dim), dtype=torch.float64)
        b = torch.zeros(dim, dtype=torch.float64)
        A = gather(Hs.reshape(-1, 6, 6)[mask].double(), r[mask] * n + c[mask], n * n)
        H[: 6 * n, : 6 * n] = A.view(n, n, 6, 6).transpose(1, 2).reshape(n * 6, n * 6)
        b[: 6 * n] = gather(vs.reshape(-1, 6)[ok].double(), p[ok], n).flatten()
        if opt:
            H[-1, -1] = calib.sum()
            b[-1] = q.sum()
            H[-1, :-1] = gather(
                cp.transpose(0, 1).reshape(-1, 6)[ok].double(), p[ok], n
            ).flatten()
            H[:-1, -1] = H[-1, :-1]
        H.diagonal().add_(ep + lm * H.diagonal())
        groups = []
        if not motion_only:
            m = (sensor[kx] > 0).float().view(len(kx), -1)
            Q = 1 / (gather(Cii, kk, len(kx)) + alpha * m + (1 - m) * eta.view(-1, nz))
            w = gather(wi, kk, len(kx)) - alpha * m * (disps[kx] - sensor[kx]).view(
                -1, nz
            )
            if opt:
                CD = gather(cd[:, :, 0], kk, len(kx))
            Ei = gather(Eii, kk, len(kx))
            for u, i in enumerate(kx.tolist()):
                active = (kk == u) & (jj >= t0) & (jj < t1)
                rows = jj[active] - t0
                E = Eij[active].reshape(-1, nz)
                if t0 <= i < t1:
                    rows = torch.cat([torch.tensor([i - t0]), rows])
                    E = torch.cat([Ei[u], E])
                idx = (6 * rows[:, None] + torch.arange(6)).flatten()
                if opt:
                    idx = torch.cat([idx, torch.tensor([dim - 1])])
                    E = torch.cat([E, CD[u, None]])
                EQ = E * Q[u]
                # Eliminate disparities in independent per-source blocks.
                H.index_put_(
                    (idx[:, None], idx[None, :]), -(EQ @ E.T).double(), accumulate=True
                )
                b.index_add_(0, idx, -(EQ @ w[u]).double())
                groups.append((idx, E))
        chol, err = torch.linalg.cholesky_ex(H)
        sol = (
            torch.zeros_like(b)
            if int(err)
            else torch.cholesky_solve(b[:, None], chol)[:, 0]
        )
        sol = sol.float()
        dx = sol[: 6 * n].view(n, 6)
        poses[t0:t1] = (SE3.exp(dx) * SE3(poses[t0:t1])).data
        if not motion_only:
            # EvT6x1 in the pinned CUDA backend excludes ix <= 0 for dz.
            adjust = sol.clone()
            adjust[:6] = 0
            dz = torch.stack(
                [Q[u] * (w[u] - adjust[idx] @ E) for u, (idx, E) in enumerate(groups)]
            )
            disps[kx] += dz.view(-1, *disps.shape[-2:])
            disps = disps.clamp(1e-6, 10)
        if opt:
            K[1] += (K[1] / K[0]) * sol[-1] * (2 * K[2])
            K[0] += sol[-1] * (2 * K[2])
    return [dx]
