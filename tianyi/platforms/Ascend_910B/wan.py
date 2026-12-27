"""Wan attention and video patch projection on Ascend."""

from torch.nn.functional import scaled_dot_product_attention


def flash_attention(q, k, v, k_lens=None, window_size=(-1, -1)):
    if window_size != (-1, -1) or (
        k_lens is not None and not (k_lens == k.shape[1]).all()
    ):
        raise ValueError("Wan-Alpha expects full attention over the padded sequence")
    q, k, v = (t.transpose(1, 2).contiguous().bfloat16() for t in (q, k, v))
    return scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous()


def project_patches(layer, x):
    """Round each 1 × 2 × 2 patch projection to BF16 before adding the bias."""
    batch, channels, frames, height, width = x.shape
    patches = x.bfloat16().unfold(3, 2, 2).unfold(4, 2, 2)
    patches = patches.permute(0, 2, 3, 4, 5, 6, 1).reshape(-1, 4 * channels)
    weights = layer.weight.permute(0, 2, 3, 4, 1).flatten(1)
    projected = patches @ weights.T + layer.bias
    features = projected.view(batch, frames, height // 2, width // 2, -1)
    return features.permute(0, 4, 1, 2, 3).contiguous()
