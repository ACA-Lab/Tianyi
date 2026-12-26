"""Generate images with Kandinsky 2.2 Prior on MetaX C500."""

from pathlib import Path

from tianyi.models.kandinsky_2_2_prior import infer as reference
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = reference.load_pipeline(config)
    movq = pipe.movq
    decode = movq.decode

    def decode_on_cpu(latents, **kwargs):
        # Kandinsky uses MoVQ's device to place the next sampling run.
        device = movq.device
        try:
            movq.cpu()
            return decode(latents.cpu(), **kwargs)
        finally:
            movq.to(device)

    movq.decode = decode_on_cpu
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(reference.__file__).with_name("config.json"), __doc__)
