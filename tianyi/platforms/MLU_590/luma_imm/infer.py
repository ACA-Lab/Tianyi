"""Generate ImageNet classes with IMM on MLU590."""

import hashlib
import io
import pickle
from functools import partial

import numpy as np
import torch
import torch_mlu  # noqa: F401
from PIL import Image
from torch.nn.functional import one_hot

from tianyi.models.luma_imm import infer
from tianyi.platforms.MLU_590.philox_scalar import draw_noise

DEVICE = torch.device("mlu:0")
CHECKPOINT_SHA = "7b4e8291e7cdd469d1e49914696c84e66e07d38f18dd7ffd3e424d8b5f742e7b"


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return load_storage
        return super().find_class(module, name)


def load_storage(data):
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


def load_checkpoint(source):
    if hashlib.file_digest(source, "sha256").hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Unexpected IMM ImageNet-256 checkpoint")
    source.seek(0)
    return CPUUnpickler(source).load()


def positional_embedding(embedding, t, dim):
    return embedding(t.cpu(), dim).to(device=t.device, dtype=t.dtype)


def load_model():
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    model, encoder, sampler = infer.load_model(
        device=DEVICE, load_checkpoint=load_checkpoint
    )
    encoder.init(DEVICE)
    for layer in (model.model.t_embedder, model.model.s_embedder):
        layer.positional_timestep_embedding = partial(
            positional_embedding, layer.positional_timestep_embedding
        )
    return model, encoder, sampler


@torch.inference_mode()
def generate(model, encoder, sampler, labels, seeds):
    # Guidance and the Euler update need FP64. Only the network uses FP32.
    noise = [draw_noise(seed, 0, 4096).reshape(4, 32, 32) for seed in seeds]
    x = (torch.from_numpy(np.stack(noise)).to(DEVICE) * model.sigma_data).cpu().double()
    classes = one_hot(torch.tensor(labels, device=DEVICE), model.label_dim).float()
    classes = torch.cat([torch.zeros_like(classes), classes])
    times = torch.linspace(
        model.T, model.eps, sampler.num_steps + 1, dtype=torch.float64
    )
    for current, following in zip(times[:-1], times[1:]):
        forecast = model.forward_model(
            model.model,
            torch.cat([x, x]).to(device=DEVICE, dtype=torch.float32),
            current.to(device=DEVICE, dtype=torch.float32).view(1, 1, 1, 1),
            following.to(device=DEVICE, dtype=torch.float32).view(1, 1, 1, 1),
            class_labels=classes,
        )
        uncond, cond = forecast.cpu().double().chunk(2)
        prediction = uncond + sampler.cfg_scale * (cond - uncond)
        x = model.euler_fm_sample_function(x, prediction, current, following)
    pixels = encoder.decode(x.to(device=DEVICE, dtype=torch.float32))
    return [
        Image.fromarray(image) for image in pixels.cpu().permute(0, 2, 3, 1).numpy()
    ]


if __name__ == "__main__":
    infer.main(load_model, generate)
