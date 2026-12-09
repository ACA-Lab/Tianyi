"""Generate images with the Blue Eye Samurai adapter for Krea 2 Turbo on C500."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from tianyi.models.krea_2_blue_eye_samurai import infer
from tianyi.models.text_to_image import run_cli


def prepare_base(source, base):
    # Keep the Hub snapshot intact and link the weights into the adapted view.
    shutil.copytree(source, base, copy_function=os.symlink)
    index = base / "model_index.json"
    config = json.loads(index.read_text())
    config["tokenizer"][1] = "Qwen2TokenizerFast"
    index.unlink()
    index.write_text(json.dumps(config))

    encoder = base / "text_encoder" / "config.json"
    config = json.loads(encoder.read_text())
    text = config["text_config"]
    # Transformers 4.57 reads the rotary layout from rope_scaling.
    rope = text["rope_parameters"]
    text["rope_scaling"] = {
        name: rope[name] for name in ("rope_type", "mrope_interleaved", "mrope_section")
    }
    encoder.unlink()
    encoder.write_text(json.dumps(config))


def load_pipeline(config):
    source = Path(snapshot_download(**config["base"]))
    with TemporaryDirectory() as directory:
        base = Path(directory) / "base"
        prepare_base(source, base)
        tokenizer = AutoTokenizer.from_pretrained(
            base / "tokenizer",
            use_fast=True,
            extra_special_tokens={},
            local_files_only=True,
        )
        return infer.load_pipeline(
            config, base=str(base), device="cuda:0", tokenizer=tokenizer
        )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
