"""Run the two-pass Replicant sampler on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import apply_fp16_bias, prepare_runtime


def main():
    prepare_runtime()
    from tianyi.models.replicant_v1_0 import infer

    def load_model(config):
        model = infer.load_model(config, device="mlu:0")
        apply_fp16_bias(model[0])
        return model

    config = Path(infer.__file__).with_name("config.json")
    run_cli(load_model, config, __doc__, generate=infer.generate)


if __name__ == "__main__":
    main()
