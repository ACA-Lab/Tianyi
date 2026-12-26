import se3_eager as s
import torch


def check(g):
    if g != 3:
        raise ValueError(g)


def inv(g, x):
    check(g)
    return s.inv(x)


def mul(g, x, y):
    check(g)
    return s.mul(x, y)


def act4(g, x, y):
    check(g)
    return s.act4(x, y)


def adjT(g, p, x):
    check(g)
    q = s.inv(p)[:, 3:]
    v = x[:, :3]
    return torch.cat(
        (s._rotate(q, v), s._rotate(q, x[:, 3:] - s._cross(p[:, :3], v))), 1
    )


def expm(g, x):
    check(g)
    y = x.cpu()
    v, p = y[:, :3], y[:, 3:]
    a = (p * p).sum(1, keepdim=True)
    b = a.sqrt()
    tiny = b < 1e-6
    imag = torch.where(
        tiny, 0.5 - a / 48 + a * a / 3840, (b.double() * 0.5).sin().div(b).float()
    )
    real = torch.where(tiny, 1 - a / 8 + a * a / 384, (b.double() * 0.5).cos().float())
    q = s._normalize(torch.cat((imag * p, real), 1))
    u = s._cross(p, v)
    r = torch.where(tiny, 0.5 - a / 24, (1 - b.cos()) / a)
    z = torch.where(tiny, 1 / 6 - a / 120, (b - b.sin()) / (a * b))
    return torch.cat((v + r * u + z * s._cross(p, u), q), 1).to(x.device)


def logm(g, x):
    check(g)
    y = x.cpu()
    v = y[:, :3]
    q = s._normalize(y[:, 3:])
    p, w = q[:, :3], q[:, 3:]
    a = (p * p).sum(1, keepdim=True)
    n = a.sqrt()
    k = torch.where(
        a < 1e-12,
        2 / w - 2 * a / (3 * w**3),
        torch.where(
            w.abs() < 1e-6,
            torch.where(w > 0, torch.pi, -torch.pi) / n,
            2 * torch.atan(n / w) / n,
        ),
    )
    p = k * p
    a = (p * p).sum(1, keepdim=True)
    b = a.sqrt() * 0.5
    z = torch.where(a < 1e-12, 1 / 12, (1 - b * b.cos() / b.sin()) / a)
    u = s._cross(p, v)
    return torch.cat((v - 0.5 * u + z * s._cross(p, u), p), 1).to(x.device)


def denied(*a):
    raise NotImplementedError("Only SE3 inference is supported")


adj = act = Jinv = as_matrix = expm_backward = logm_backward = inv_backward = (
    mul_backward
) = adj_backward = adjT_backward = act_backward = act4_backward = denied
