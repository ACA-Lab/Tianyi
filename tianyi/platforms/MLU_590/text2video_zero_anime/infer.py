"""Animate a text prompt with PAIR's anime DreamBooth checkpoint."""

from tianyi.platforms.MLU_590.text2video_zero import generate


def prepare(pipe):
    from . import attention, conditioning, spatial, transformer

    conditioning.install(pipe)
    attention.install()
    transformer.install(pipe.unet)
    spatial.install(pipe.unet)


if __name__ == "__main__":
    generate("text2video_zero_anime", __doc__, a100_noise=True, prepare=prepare)
