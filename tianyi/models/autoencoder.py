"""Autoencoder with a float32 latent decode boundary."""

from diffusers import AutoencoderKL


class Float32Decoder(AutoencoderKL):
    def decode(self, z, *args, **kwargs):
        return super().decode(z.float(), *args, **kwargs)
