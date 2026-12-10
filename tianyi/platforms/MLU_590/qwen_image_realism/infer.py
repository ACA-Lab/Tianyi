"""Generate images with the Qwen-Image Realism adapter on MLU590."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from torch import nn

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


class QuantoDenseLinear(nn.Linear):
    def forward(self, inputs):
        shape = (*inputs.shape[:-1], self.out_features)
        inputs = inputs.reshape(-1, self.in_features).to(self.weight.dtype)
        outputs = torch.matmul(inputs, self.weight.t()).reshape(shape)
        return outputs if self.bias is None else outputs + self.bias


def materialize_qint8(model, exclude=()):
    info = torch.iinfo(torch.int8)
    for name, layer in model.named_modules():
        if name in exclude:
            continue
        if isinstance(layer, nn.Conv2d):
            raise ValueError(
                f"Expected linear Quanto weights, found convolution {name}"
            )
        if isinstance(layer, nn.Linear):
            weight = layer.weight.detach()
            scale = weight.abs().amax(dim=1, keepdim=True) / info.max
            quantized = (
                (weight / scale).round().clamp(info.min, info.max).to(torch.int8)
            )
            # Quanto's CUDA path multiplies BF16 scales by INT8 values before matmul.
            layer.weight = nn.Parameter(scale * quantized, requires_grad=False)
            layer.__class__ = QuantoDenseLinear


def load_pipeline(config):
    import diffusers.utils.import_utils as imports

    imports._xformers_available = False
    import diffusers_mlu  # noqa: F401
    from diffusers import QwenImagePipeline, QwenImageTransformer2DModel
    from transformers import Qwen2_5_VLForConditionalGeneration

    set_precision()
    local = snapshot_download(**config["base"])
    settings = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        local, subfolder="text_encoder", **settings
    )
    materialize_qint8(encoder)
    transformer = QwenImageTransformer2DModel.from_pretrained(
        local, subfolder="transformer", **settings
    )
    materialize_qint8(transformer, exclude=("proj_out",))
    pipe = QwenImagePipeline.from_pretrained(
        local, text_encoder=encoder, transformer=transformer, **settings
    )
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="lora"
    )
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/qwen_image_realism/config.json",
        __doc__,
        sampling_overrides={"generator_device": "mlu:0", "guidance_scale": None},
    )
