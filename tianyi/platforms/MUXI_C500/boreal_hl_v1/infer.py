"""Generate Boreal-HL v1 videos on MetaX C500."""

import os
from pathlib import Path

from tianyi.models.boreal_hl_v1 import infer
from tianyi.models.hunyuan_native import generate_lora_clips


def main():
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    generate_lora_clips(
        Path(infer.__file__).with_name("config.json"), __doc__, infer.configure_boreal
    )


if __name__ == "__main__":
    main()
