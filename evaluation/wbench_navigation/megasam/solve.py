import torch


def focal(a):
    (
        poses,
        d,
        intr,
        prior,
        target,
        weight,
        eta,
        ii,
        jj,
        cal,
        cp,
        cd,
        q,
        H,
        v,
        ei,
        ej,
        c,
        w,
        start,
        end,
        it,
        model,
        lm,
        ep,
        motion,
        opt,
        alpha,
    ) = a
    assert (it, model, motion, opt) == (1, 2, False, True)
    ii, jj = ii.tolist(), jj.tolist()
    assert len(ii) == len(jj) > 0 and all(
        0 <= i < end and 0 <= j < end and i != j for i, j in zip(ii, jj)
    )
    keys = sorted(set(range(start, end)).union(ii))
    n = 6 * (end - start) + 1
    A = torch.zeros(n, n, dtype=torch.float64)
    b = torch.zeros(n, dtype=torch.float64)
    A[-1, -1] = cal.sum()
    b[-1] = q.sum()

    def block(i):
        return slice((i - start) * 6, (i - start + 1) * 6)

    for k, (i, j) in enumerate(zip(ii, jj)):
        for u, r in enumerate((i, j)):
            if r < start:
                continue
            b[block(r)] += v[u, k]
            A[-1, block(r)] += cp[k, u, 0]
            for z, s in enumerate((i, j)):
                if s >= start:
                    A[block(r), block(s)] += H[2 * u + z, k]
    A[:-1, -1] = A[-1, :-1]
    A.diagonal().add_(ep + lm * A.diagonal())

    def group(slot, r):
        E = torch.zeros(n, c.shape[1])
        C = torch.zeros_like(c[0])
        W = torch.zeros_like(w[0])
        for k, i in enumerate(ii):
            if i != r:
                continue
            C += c[k]
            W += w[k]
            if i >= start:
                E[block(i)] += ei[k]
            if jj[k] >= start:
                E[block(jj[k])] += ej[k]
            E[-1] += cd[k, :, 0]
        mask = prior[r].flatten() > 0
        C += torch.where(mask, alpha, eta[slot].flatten())
        W -= mask.float() * alpha * (d[r] - prior[r]).flatten()
        return E, C.reciprocal(), W

    for slot, r in enumerate(keys):
        E, Q, W = group(slot, r)
        A -= (E * Q) @ E.T
        b -= (E * Q) @ W
    L, info = torch.linalg.cholesky_ex(A)
    x = (
        torch.zeros(n)
        if info.item()
        else torch.cholesky_solve(b[:, None], L).flatten().float()
    )
    dx = x[:-1].view(-1, 6).clone()
    x[:6] = 0  # original EvT6x1 skips destination index 0
    dz = []
    for slot, r in enumerate(keys):
        E, Q, W = group(slot, r)
        dz.append(Q * (W - x[:-1] @ E[:-1] - x[-1] * E[-1]))
    return dx, torch.stack(dz), x[-1:]
