"""Apply the style of a reference image to a source image on MetaX C500."""

from functools import partial
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MUXI_C500.qwen_edit import use_pytorch_attention


def load_style_adapter(pipe, snapshot, name):
    # The checkpoint names the transformer modules directly and uses PEFT's default adapter label.
    weights = load_file(hf_hub_download(**snapshot))
    weights = {
        key.replace(".default.", f".{name}."): value for key, value in weights.items()
    }
    pipe.transformer.load_lora_adapter(weights, prefix=None, adapter_name=name)


def main():
    use_pytorch_attention()
    from tianyi.models.qwen_2511_style_transfer import infer

    run_cli(
        partial(infer.load_pipeline, load_adapter=load_style_adapter),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
