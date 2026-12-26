import torch
from coupling import coupling
from motion_project import projection
from retraction import retraction_
from solve import focal


def motion(H, v, ii, jj, start, end, lm, ep):
    n = 6 * (end - start)
    A = torch.zeros(n, n, dtype=torch.float64)
    b = torch.zeros(n, dtype=torch.float64)
    for k, edge in enumerate(zip(ii.tolist(), jj.tolist())):
        for u, i in enumerate(edge):
            if i < start:
                continue
            r = 6 * (i - start)
            b[r : r + 6] += v[u, k]
            for z, j in enumerate(edge):
                if j < start:
                    continue
                c = 6 * (j - start)
                A[r : r + 6, c : c + 6] += H[2 * u + z, k]
    A.diagonal().add_(ep + lm * A.diagonal())
    L, info = torch.linalg.cholesky_ex(A)
    return (
        torch.zeros(n)
        if info.item()
        else torch.cholesky_solve(b[:, None], L).flatten().float()
    ).view(-1, 6)


@torch.no_grad()
def ba(*args):
    a = [
        x.detach().cpu().contiguous() if isinstance(x, torch.Tensor) else x
        for x in args
    ]
    p, d, K, prior, target, weight, eta, ii, jj = a[:9]
    start, end, it, model, lm, ep, only, opt, alpha = a[19:]
    assert model == 2 and it >= 1 and 0 <= start < end <= len(p)
    assert not opt or it == 1 and not only
    active = d
    dz = di = None
    keys = torch.unique(torch.cat([torch.arange(start, end), ii]))
    for k in range(it):
        if opt:
            dx, dz, di = focal(a)
        else:
            params = p, active, K, target, weight, ii, jj
            H, v = projection(*params)
            if only:
                dx = motion(H, v, ii, jj, start, end, lm, ep)
            else:
                u = coupling(*params)
                M = len(ii)
                # A decoupled scalar block leaves the fixed-intrinsic system unchanged.
                a[1] = active
                a[9:19] = [
                    torch.ones(1, 1, 1),
                    torch.zeros(M, 2, 1, 6),
                    torch.zeros(M, d[0].numel(), 1),
                    torch.zeros(1, 1),
                    H,
                    v,
                    u["Eii"],
                    u["Eij"],
                    u["Cii"],
                    u["wi"],
                ]
                a[21] = 1
                a[26] = True
                dx, dz, _ = focal(a)
        retraction_(p, dx, start, end)
        if not only:
            active[keys] += dz.view(-1, *d.shape[1:])
            active = active.clamp(1e-6, 10.0)
        if opt:
            ratio = K[1] / K[0]
            K[1] += ratio * di[0] * (K[2] * 2)
            K[0] += di[0] * (K[2] * 2)
    for x, y in zip(args[:3], (p, d, K)):
        if x.data_ptr() != y.data_ptr() or x.device != y.device:
            x.copy_(y)
    return [None if z is None else z.to(args[0].device) for z in (dx, dz, di)]
