"""Generate video with Mochi 1 Preview on MLU590."""

import json
import sys
from pathlib import Path


def resolve_checkpoint(config):
    from tianyi.models.modelscope_files import download_files

    platform = json.loads(Path(__file__).with_name("config.json").read_text())
    return download_files(config["checkpoint"]["repo_id"], **platform["modelscope"])


def main():
    # Use the native T5 normalization and attention used in the MLU run.
    for backend in ("deepspeed", "transformer_engine", "xformers", "peft"):
        sys.modules[backend] = None
    sys.modules["apex.normalization"] = None

    import torch

    from tianyi.models.mochi_1_preview.infer import generate
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(8)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/mochi_1_preview/config.json"
    generate(config, device="mlu:0", resolve_checkpoint=resolve_checkpoint)


if __name__ == "__main__":
    main()
