"""Draw SEINE's initial latent, VAE sample and DDPM noise in order."""

from tianyi.platforms.Ascend_910B.noise import PhiloxNoise, sfu_noise


class VideoNoise(PhiloxNoise):
    def __call__(self, shape, *, device, dtype):
        values = sfu_noise(
            shape,
            generator=self.generator,
            counter=self.counter,
            device=device,
            dtype=dtype,
        )
        # Each draw for a 16-frame clip fits in one Philox block.
        self.counter += 1
        return values
