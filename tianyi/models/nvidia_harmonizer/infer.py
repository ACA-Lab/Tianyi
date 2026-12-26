"""Enhance one image with the non-temporal NVIDIA Harmonizer checkpoint."""

import io
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.transforms import functional as F

from tianyi.models.image_to_image import run_cli


def load_model(config):
    import transformer_engine.pytorch  # noqa: F401  # Registers tex_ts.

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
    return torch.jit.load(packed).eval()


@torch.inference_mode()
def edit(model, request, sampling, *, device="cuda:0"):
    with Image.open(request["image"]) as source:
        original = source.convert("RGB")
    resized = original.resize(sampling["input_size"], Image.Resampling.BILINEAR)
    tensor = F.normalize(F.to_tensor(resized), [0.5], [0.5])
    tensor = tensor[None, :, None].to(device=device, dtype=torch.bfloat16)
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
        Path(__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
