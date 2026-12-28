"""CPU inference subset of DROID's SE3 operations. Quaternion storage x y z w."""

import torch


def cat(xs, dim=0):
    return SE3(torch.cat([x.data for x in xs], dim))


def cross(a, b):
    return torch.linalg.cross(a, b)


def rotate(q, v):
    t = 2 * cross(q[..., :3], v)
    return v + q[..., 3:] * t + cross(q[..., :3], t)


def compose(a, b):
    u, v = a[..., :3], b[..., :3]
    q = torch.cat(
        [
            a[..., 3:] * v + b[..., 3:] * u + cross(u, v),
            a[..., 3:] * b[..., 3:] - (u * v).sum(-1, True),
        ],
        -1,
    )
    return torch.nn.functional.normalize(q, dim=-1)


class Sim3:
    pass


class SE3:
    def __init__(self, data):
        self.data = data

    @staticmethod
    def Identity(*shape, **kwargs):
        data = torch.zeros((*shape, 7), **kwargs)
        data[..., 6] = 1.0
        return SE3(data)

    def __getitem__(self, index):
        return SE3(self.data[index])

    def split(self):
        return self.data[..., :3], self.data[..., 3:]

    def inv(self):
        t, q = self.split()
        qi = torch.cat([-q[..., :3], q[..., 3:]], -1)
        return SE3(torch.cat([-rotate(qi, t), qi], -1))

    def __mul__(self, b):
        t, q = self.split()
        if isinstance(b, SE3):
            u, v = b.split()
            return SE3(torch.cat([t + rotate(q, u), compose(q, v)], -1))
        v = rotate(q, b[..., :3])
        if b.size(-1) == 3:
            return v + t
        z = b[..., 3:4]
        return torch.cat([v + t * z, z], -1)

    def adjT(self, b):
        t, q = self.inv().split()
        v = rotate(q, b[..., :3])
        w = rotate(q, b[..., 3:]) + cross(t, v)
        return torch.cat([v, w], -1)

    def matrix(self):
        t, q = self.split()
        a = (
            torch.eye(4, device=t.device, dtype=t.dtype)
            .expand(*t.shape[:-1], 4, 4)
            .clone()
        )
        a[..., :3, 3] = t
        a[..., :3, :3] = (
            rotate(q[..., None, :], a[..., :3, :3]).transpose(-2, -1).clone()
        )
        return a

    @staticmethod
    def exp(d):
        t, w = d[..., :3], d[..., 3:]
        th2 = w.square().sum(-1, True)
        th = th2.sqrt()
        tiny = th2 < 1.0e-5
        k = torch.where(tiny, 0.5 - th2 / 48, torch.sin(0.5 * th) / th)
        B = torch.where(tiny, 0.5 - th2 / 24, (1 - torch.cos(th)) / th2)
        C = torch.where(tiny, 1 / 6 - th2 / 120, (th - torch.sin(th)) / (th * th2))
        wx = cross(w, t)
        return SE3(
            torch.cat([t + B * wx + C * cross(w, wx), k * w, torch.cos(0.5 * th)], -1)
        )

    def log(self):
        t, q = self.split()
        q = torch.where(q[..., 3:] < 0, -q, q)
        length = torch.linalg.vector_norm(q[..., :3], dim=-1, keepdim=True)
        theta = 2 * torch.atan2(length, q[..., 3:])
        w = q[..., :3] * torch.where(
            length < 1.0e-6, 2 + length.square() / 3, theta / length
        )
        c = torch.where(
            theta < 0.01,
            1 / 12 + theta.square() / 720,
            (1 - 0.5 * theta / torch.tan(0.5 * theta)) / theta.square(),
        )
        wx = cross(w, t)
        return torch.cat([t - 0.5 * wx + c * cross(w, wx), w], -1)

    def retr(self, dx):
        return self.exp(dx) * self
