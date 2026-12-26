"""Generate images with UniDiffuser v1 on MLU590."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_mlu  # noqa: F401
from diffusers import UniDiffuserPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/unidiffuser_v1/config.json"


def load_pipeline(config):
    snapshot = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    index = json.loads((snapshot / "model_index.json").read_text())
    # Diffusers ships the two classes listed under the original library name.
    for name in ("text_decoder", "unet"):
        index[name][0] = "diffusers"

    with TemporaryDirectory(prefix="unidiffuser-") as directory:
        root = Path(directory)
        (root / "model_index.json").write_text(json.dumps(index) + "\n")
        components = {
            Path(name).parts[0] for name in config["component_files"] if "/" in name
        }
        for name in sorted(components):
            (root / name).symlink_to(snapshot / name, target_is_directory=True)
        pipe = UniDiffuserPipeline.from_pretrained(
            root,
            torch_dtype=torch.float16,
            use_safetensors=False,
            local_files_only=True,
        )
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
