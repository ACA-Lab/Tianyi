"""Keep CLIP residuals in FP32 between FP16 layer normalizations on C500."""

from torch.nn import functional as F


def widen_residual(layer, inputs):
    hidden, *rest = inputs
    return (hidden.float(), *rest)


def clip_layer_norm(layer, hidden):
    # CLIP rounds each residual to FP16 before computing LayerNorm in FP32.
    return F.layer_norm(
        hidden.half().float(),
        layer.normalized_shape,
        layer.weight.float(),
        layer.bias.float(),
        layer.eps,
    ).half()
