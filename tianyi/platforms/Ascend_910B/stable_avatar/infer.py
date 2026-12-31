"""Animate a portrait from speech with StableAvatar on one Ascend 910B."""

import torch
from torch.nn.utils.parametrize import register_parametrization
from wan.pipeline import wan_inference_long_pipeline
from wan.utils.fp8_optimization import replace_parameters_by_name

from tianyi.models.stable_avatar.infer import load_pipeline, main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


class Float32Operand(torch.nn.Module):
    def forward(self, tensor):
        return tensor.float()


def latent_noise(shape, *, generator, device, dtype):
    # The zero-mean shift clears negative zero before the BF16 cast.
    noise = sfu_noise(shape, generator=generator, device="cpu", dtype=torch.float32)
    return noise.add_(0.0).to(dtype).to(device)


def load_npu_pipeline(checkpoint, config):
    pipe = load_pipeline(checkpoint, config)
    transformer = pipe.transformer
    replace_parameters_by_name(transformer, ["modulation"], device="npu:0")
    transformer.freqs = torch.view_as_real(transformer.freqs).float().to("npu:0")
    pipe.to(device="npu:0")

    # Wan takes the input dtype from the first weight. Keep the parameters in
    # BF16 and cast only the operands of the three time projections.
    for name in ("time_embedding.0", "time_embedding.2", "time_projection.1"):
        layer = transformer.get_submodule(name)
        for field in ("weight", "bias"):
            register_parametrization(layer, field, Float32Operand(), unsafe=True)
    return pipe


if __name__ == "__main__":
    use_fp32()
    wan_inference_long_pipeline.draw_noise = latent_noise
    main(loader=load_npu_pipeline, device="cpu")
