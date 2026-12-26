"""Edit an input image with Kandinsky 2.1 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.kandinsky_2_1_img2img import infer

    def load(config):
        pipe = infer.load_pipeline(config, offload_device="mlu:0")
        pipe.decoder_pipe.scheduler = pipe.scheduler
        return pipe

    set_precision()
    run_cli(load, infer.edit, Path(infer.__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
