"""Run the IMM DiT and VAE on one Ascend 910B."""

import io
import pickle
from functools import partial

import torch
import torch_npu  # noqa: F401
from _imm_normal import normal
from diffusers import AutoencoderKL

from tianyi.models.luma_imm import infer
from tianyi.platforms.Ascend_910B.noise import philox_pair


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(
                io.BytesIO(data), map_location="cpu", weights_only=True
            )
        return super().find_class(module, name)


def positional_embedding(embed, times, dim):
    return embed(times.cpu(), dim).to(times)


def place_dit(net, device):
    # Keep FP64 time embeddings, guidance and Euler updates on the host.
    def to_device(module, args, kwargs):
        return tuple(arg.to(device) for arg in args), {
            "class_labels": kwargs["class_labels"].to(device)
        }

    net.to(device)
    net.register_forward_pre_hook(to_device, with_kwargs=True)
    net.register_forward_hook(lambda module, args, output: output.cpu())
    for layer in (net.s_embedder, net.t_embedder):
        layer.positional_timestep_embedding = partial(
            positional_embedding, layer.positional_timestep_embedding
        )


def load_model():
    torch.npu.set_device(0)
    torch.npu.conv.allow_hf32 = torch.npu.matmul.allow_hf32 = True
    model, encoder, sampler = infer.load_model(
        "cpu", read_checkpoint=lambda source: CPUUnpickler(source).load()
    )
    encoder._vae = (
        AutoencoderKL.from_pretrained(
            encoder.vae_name,
            local_files_only=True,
            torch_dtype=encoder.dtype,
            use_safetensors=True,
        )
        .eval()
        .requires_grad_(False)
        .to("npu:0")
    )
    place_dit(model.model, encoder._vae.device)
    return model, encoder, sampler


@torch.inference_mode()
def generate(model, encoder, sampler, labels, seeds):
    shape = torch.Size((model.img_channels, model.img_resolution, model.img_resolution))
    latents = torch.stack(
        [
            torch.from_numpy(normal(*philox_pair(seed, shape.numel()))).view(shape)
            for seed in seeds
        ]
    )
    latents = infer.sample(
        model, sampler, (latents * model.sigma_data).double(), labels
    )
    return infer.decode(encoder, latents.float().to(encoder._vae.device))


if __name__ == "__main__":
    infer.main(load_model, generate)
