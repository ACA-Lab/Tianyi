"""Generate the InstantMesh views and mesh on one 910B."""

from diffusers.models.autoencoders import vae

from tianyi.models.instantmesh import infer

from ..cpu_noise import cpu_noise, start_generator
from ..device import use_fp32
from ..zero123plus_noise import view_noise


def generate_views(pipe, image, seed, steps):
    # The initial latent and Euler updates share a separate CPU generator.
    def sample(shape, *, generator, device, dtype, **kwargs):
        return cpu_noise(worker, generator, shape, dtype).to(device)

    with start_generator() as worker, view_noise(vae, seed, sample):
        return infer.generate_views(pipe, image, seed, steps)


def run(main):
    use_fp32()
    main(device="npu:0", view_generator=generate_views)


if __name__ == "__main__":
    run(infer.main)
