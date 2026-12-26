"""Exact original integer patch extraction without materializing an unfold view."""

import torch

CALLS = []


def extract_patches(images, topleft, psize):
    assert images.device.type == topleft.device.type == "mlu" and images.ndim == 4
    bs, c, h, w = images.shape
    n = topleft.shape[1]
    axis = torch.arange(psize, device=images.device, dtype=torch.long)
    patches = []
    for b in range(bs):
        x = topleft[b, :, 0].long()[:, None, None] + axis[None, None, :]
        y = topleft[b, :, 1].long()[:, None, None] + axis[None, :, None]
        index = (y * w + x).reshape(1, -1).expand(c, -1)
        patch = images[b].reshape(c, h * w).gather(1, index)
        patches.append(patch.reshape(c, n, psize, psize).permute(1, 0, 2, 3))
    out = torch.stack(patches)
    CALLS.append(
        dict(
            image_shape=list(images.shape),
            topleft_shape=list(topleft.shape),
            psize=psize,
            output_shape=list(out.shape),
            device=str(out.device),
            dtype=str(out.dtype),
        )
    )
    return out


def extract_score_patches(patch_feat, batch_indices_score, x_indices, y_indices, ssize):
    # Preserve author's exact batch_indices_score semantics. In the released
    # batch=1 pipeline it is all zeros; do not silently change it to arange(B*S*N).
    assert (
        patch_feat.shape[0] == 1
        and torch.count_nonzero(batch_indices_score).item() == 0
    )
    source = patch_feat[0, 0, 0].unsqueeze(0)
    topleft = torch.stack([y_indices, x_indices], -1).unsqueeze(0)
    return extract_patches(source, topleft, ssize).squeeze(0)
