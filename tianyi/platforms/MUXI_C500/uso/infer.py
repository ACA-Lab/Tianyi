"""Generate images with USO's rank-128 subject adapter on MetaX C500."""

from itertools import count
from pathlib import Path

import torch

from tianyi.models.uso import infer
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal

REFERENCE_SEED = 8543708726331915


def initial_noise(num_samples, height, width, device, dtype, seed):
    from uso.flux.sampling import get_noise

    latent = get_noise(num_samples, height, width, device, dtype, seed)
    values = normal(seed, latent.numel())
    return latent.copy_(torch.from_numpy(values).to(dtype).view_as(latent))


def load_pipeline(config):
    model, reference = infer.load_pipeline(config)
    from uso.flux import pipeline

    pipeline.get_noise = initial_noise
    # The reference VAE shares one A100 generator across prompts.
    offsets = count(0, 4)

    def posterior(z):
        mean, logvar = z.chunk(2, dim=1)
        values = normal(REFERENCE_SEED, mean.numel(), start_offset=next(offsets))
        noise = torch.from_numpy(values).view_as(mean).to(mean.device)
        return mean + torch.exp(0.5 * logvar) * noise

    model.ae.reg.forward = posterior
    return model, reference


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate,
    )
