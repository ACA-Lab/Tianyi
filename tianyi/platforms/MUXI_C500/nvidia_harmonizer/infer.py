"""Enhance an RGB image with NVIDIA Harmonizer on MetaX C500."""

import io
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.transforms import functional as F

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).parents[3] / "models/nvidia_harmonizer/config.json"


def rms_norm(x, weight, eps, sm_margin, zero_centered_gamma):
    values = x.float()
    variance = values.square().sum(-1, keepdim=True) / values.shape[-1]
    return (values / torch.sqrt(variance + eps) * weight.float()).to(x.dtype)


def first_conv(x, weight, bias):
    # Accumulate 3x3x3 patches in FP32 and round to BF16 before adding the bias.
    image = x.cpu().float()
    kernel = weight.cpu().float().permute(0, 2, 3, 4, 1).reshape(96, 81)
    bias = bias.cpu()
    rows = []
    for top in range(0, 576, 64):
        strip = image[:, :, :, top : top + 66]
        patches = strip.unfold(3, 3, 1).unfold(4, 3, 1)
        patches = patches.permute(0, 3, 4, 2, 5, 6, 1).reshape(-1, 81)
        rows.append((patches @ kernel.T).bfloat16() + bias)
    pixels = torch.cat(rows).view(576, 1024, 96).permute(2, 0, 1)
    return pixels.contiguous()[None, :, None].to(x.device)


ops = torch.library.Library("tex_ts", "DEF")
ops.define(
    "rmsnorm_fwd_inf_ts(Tensor x, Tensor weight, float eps, int sm_margin, "
    "bool zero_centered_gamma) -> Tensor"
)
ops.impl("rmsnorm_fwd_inf_ts", rms_norm, "CUDA")
ops.define("first_conv(Tensor x, Tensor weight, Tensor bias) -> Tensor")
ops.impl("first_conv", first_conv, "CUDA")


def load_model(config):
    path = hf_hub_download(**config["checkpoint"])
    model = torch.jit.load(path, map_location="cuda:0").eval()
    for node in model.graph.nodes():
        if (
            node.kind() == "prim::Constant"
            and "value" in node.attributeNames()
            and node.kindOf("value") == "t"
        ):
            value = node.t("value")
            # TorchScript uses these zero-dimensional constants for CPU shape arithmetic.
            if value.ndim == 0 and value.is_cuda:
                node.t_("value", value.cpu())

    packed = io.BytesIO()
    torch.jit.save(model, packed)
    del model
    torch.cuda.empty_cache()
    packed.seek(0)
    model = torch.jit.load(packed).eval()
    graph = model.graph
    conv = next(node for node in graph.nodes() if node.kind() == "aten::_convolution")
    first = graph.create("tex_ts::first_conv", list(conv.inputs())[:3])
    first.output().setType(conv.output().type())
    first.insertBefore(conv)
    conv.output().replaceAllUsesWith(first.output())
    conv.destroy()
    return model


@torch.inference_mode()
def edit(model, request, sampling):
    with Image.open(request["image"]) as source:
        original = source.convert("RGB")
    resized = original.resize(sampling["input_size"], Image.Resampling.BILINEAR)
    tensor = F.normalize(F.to_tensor(resized), [0.5], [0.5])
    tensor = tensor[None, :, None].to(device="cuda:0", dtype=torch.bfloat16)
    restored = model(tensor)
    if restored.shape != tensor.shape or not torch.isfinite(restored).all():
        raise ValueError(f"Invalid Harmonizer output for {request['image']}")
    rgb = (restored[0, :, 0].float().cpu() * 0.5 + 0.5).clamp(0, 1)
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    F.to_pil_image(rgb).resize(original.size, Image.Resampling.BILINEAR).save(output)


if __name__ == "__main__":
    run_cli(
        load_model,
        edit,
        CONFIG,
        __doc__,
        prompt_required=False,
    )
