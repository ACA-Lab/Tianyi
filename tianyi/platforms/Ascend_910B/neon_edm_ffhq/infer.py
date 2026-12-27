import hashlib
import pickle
from functools import partial

import torch
from generate import edm_sampler
from PIL import Image
from torch.nn import functional as F

from tianyi.models.neon_edm_ffhq.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block

CHECKPOINT_SHA256 = "20b43a1d52eb87d4af5e8bc2bbf7a49f66f0cea2d51c1a3429d25eaf4861354a"


def resample(x, *, resize, conv):
    return conv(resize(x))


def adapt_resampling(net):
    # The [1, 1] filter replicates pixels on the way up and averages 2×2 blocks on the way down.
    for layer in net.modules():
        if not (getattr(layer, "up", False) or getattr(layer, "down", False)):
            continue
        if layer.fused_resample or not torch.equal(
            layer.resample_filter, torch.full((1, 1, 2, 2), 0.25)
        ):
            raise ValueError("Unexpected Neon resampling filter")
        resize = (
            partial(F.interpolate, scale_factor=2, mode="nearest")
            if layer.up
            else partial(F.avg_pool2d, kernel_size=2)
        )
        layer.up = layer.down = False
        layer.forward = partial(resample, resize=resize, conv=layer.forward)


class Denoiser:
    """Keep the EDM solver state in FP64 on CPU and evaluate the network in FP32."""

    def __init__(self, net):
        self.net = net.to("npu:0")
        self.sigma_min = net.sigma_min
        self.sigma_max = net.sigma_max
        self.round_sigma = net.round_sigma

    def __call__(self, x, sigma, labels):
        return self.net(x.float().to("npu:0"), sigma.float().to("npu:0"), labels).cpu()


@torch.inference_mode()
def generate(checkpoint, output, seed, count, *, steps, batch_size):
    with open(checkpoint, "rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Neon checkpoint does not match the pinned EMA")
        source.seek(0)
        net = pickle.load(source)["ema"]
    adapt_resampling(net)
    denoise = Denoiser(net)
    output.mkdir(parents=True, exist_ok=True)
    batches = (count + batch_size - 1) // batch_size
    for batch in torch.arange(seed, seed + count).tensor_split(batches):
        seeds = batch.tolist()
        latents = torch.stack(
            [torch.from_numpy(normal_block(s, (3, 64, 64), 0)) for s in seeds]
        )
        images = edm_sampler(
            denoise, latents, num_steps=steps, S_churn=0, randn_like=torch.zeros_like
        )
        pixels = (images * 127.5 + 128).clip(0, 255).byte().permute(0, 2, 3, 1).numpy()
        for index, image in zip(seeds, pixels, strict=True):
            Image.fromarray(image).save(output / f"{index:06d}.png")


if __name__ == "__main__":
    use_fp32()
    main(generate=generate)
