"""MLU nullspace for VGGSfM's original multi-view projection residual.

The CUDA implementation takes the smallest eigenvector of T.T @ T.
The same vector is the smallest right singular vector of T. Using the
unsquared residual matrix retains more FP32 precision on MLU.
This helper does not port the rest of VGGSfM or its unused PnP path.
"""

import torch


def smallest_gram_eigenvector(terms):
    assert terms.device.type == "mlu" and terms.dtype == torch.float32
    assert terms.ndim == 4 and terms.shape[-2:] == (3, 4)
    matrix = terms.reshape(terms.shape[0], -1, 4)
    matrix = matrix / matrix.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-20)
    cols = list(matrix.unbind(-1))
    eye = torch.eye(4, dtype=matrix.dtype, device=matrix.device).expand(
        matrix.shape[0], 4, 4
    )
    vectors = list(eye.unbind(-1))
    # One-sided Jacobi SVD for four columns. Rotate the unsquared residual
    # columns, avoiding both unsupported eigh and native SVD rank-deficiency.
    for sweep in range(16):
        for p, q in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
            x, y = cols[p], cols[q]
            alpha = (x * x).sum(-1)
            beta = (y * y).sum(-1)
            gamma = (x * y).sum(-1)
            diff = beta - alpha
            denom = diff.abs() + torch.sqrt(diff * diff + 4 * gamma * gamma)
            sign = torch.where(diff >= 0, torch.ones_like(diff), -torch.ones_like(diff))
            t = (
                sign
                * (2 * gamma)
                / torch.where(denom > 0, denom, torch.ones_like(denom))
            )
            c = torch.rsqrt(1 + t * t)
            ss = t * c
            cols[p] = c[:, None] * x - ss[:, None] * y
            cols[q] = ss[:, None] * x + c[:, None] * y
            x, y = vectors[p], vectors[q]
            vectors[p] = c[:, None] * x - ss[:, None] * y
            vectors[q] = ss[:, None] * x + c[:, None] * y
    norm2 = torch.stack([(x * x).sum(-1) for x in cols], -1)
    index = norm2.argmin(-1)
    v = torch.stack(vectors, -1)
    return v.gather(-1, index[:, None, None].expand(-1, 4, 1)).squeeze(-1)


def triangulate(cameras, points, mask=None):
    assert cameras.device.type == points.device.type == "mlu"
    assert cameras.dtype == points.dtype == torch.float32
    # Original VGGSfM projection/ray equations, unchanged.
    b, n, _ = points.shape
    homo = torch.cat(
        [points, torch.ones(b, n, 1, dtype=cameras.dtype, device=cameras.device)], -1
    )
    directions = homo / torch.norm(homo, dim=-1, keepdim=True)
    outer = torch.einsum("bni,bnj->bnij", directions, directions)
    terms = cameras - torch.einsum("bnij,bnik->bnjk", outer, cameras)
    if mask is not None:
        terms = terms * mask[:, :, None, None]
    vector = smallest_gram_eigenvector(terms)
    return vector[:, :3] / vector[:, -1:]
