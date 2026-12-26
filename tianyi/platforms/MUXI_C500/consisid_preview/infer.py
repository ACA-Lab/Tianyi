"""Generate a reference-conditioned ConsisID video on MetaX C500."""

from functools import partial
from pathlib import Path

import numpy as np
import torch
from diffusers.models.autoencoders import vae
from diffusers.pipelines.consisid import pipeline_consisid
from diffusers.schedulers import scheduling_dpm_cogvideox
from diffusers.utils.torch_utils import randn_tensor
from huggingface_hub import hf_hub_download

from tianyi.models.consisid_preview import infer
from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def sample_noise(shape, *, generator, **kwargs):
    offset = generator.get_offset()
    native = randn_tensor(shape, generator=generator, **kwargs)
    values = normal(generator.initial_seed(), native.numel(), start_offset=offset)
    # The A100 BF16 draw rounds zero to positive zero.
    return torch.from_numpy(values + np.float32(0)).reshape(shape).to(native)


def time_projection(frequencies, layer, args, output):
    phase = args[0].cpu().float()[:, None] * frequencies
    return torch.cat((phase.cos(), phase.sin()), dim=1).to(output)


def time_linear(width, layer, args, output):
    x = args[0].cpu()
    weight = layer.weight.cpu()
    # A100 rounds each split to BF16 before summing the partial products.
    products = [
        matmul(a, w.T).bfloat16().float()
        for a, w in zip(x.split(width, dim=1), weight.split(width, dim=1))
    ]
    return (sum(products).bfloat16() + layer.bias.cpu()).to(output)


class ConsisIDPipeline(infer.ConsisIDPipeline):
    def enable_model_cpu_offload(self, *args, **kwargs):
        super().enable_model_cpu_offload(*args, **kwargs)
        path = Path("/assets/consisid-frequencies.npy")
        if not path.is_file():
            path = Path("/workspace/outputs/consisid-frequencies.npy")
        frequencies = torch.from_numpy(np.load(path))
        model = self.transformer
        model.time_proj.register_forward_hook(partial(time_projection, frequencies))
        model.time_embedding.linear_1.register_forward_hook(partial(time_linear, 384))
        model.time_embedding.linear_2.register_forward_hook(partial(time_linear, 128))


if __name__ == "__main__":
    hf_hub_download(
        infer.REPO, "face_encoder/parsing_parsenet.pth", revision=infer.REVISION
    )
    vae.randn_tensor = sample_noise
    pipeline_consisid.randn_tensor = sample_noise
    scheduling_dpm_cogvideox.randn_tensor = sample_noise
    infer.ConsisIDPipeline = ConsisIDPipeline
    infer.main()
