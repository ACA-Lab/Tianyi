"""Roll out the author's five-step camera trajectory from an input image."""

import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModel, dynamic_module_utils

from tianyi.models.video_diffusion import read_requests


def relative_import_files(module_file):
    # Transformers 4.48.2 repeatedly visits PSI's cyclic relative imports.
    entry = Path(module_file)
    seen = {entry}
    pending = [entry]
    files = []
    while pending:
        for name in dynamic_module_utils.get_relative_imports(str(pending.pop())):
            path = entry.with_name(f"{name}.py")
            if path not in seen:
                seen.add(path)
                pending.append(path)
                files.append(str(path))
    return files


def load_predictor(checkpoint, device="cuda:0"):
    source = snapshot_download(**checkpoint)
    original_import_files = dynamic_module_utils.get_relative_import_files
    original_load = dcp.load

    def load_local(*args, no_dist, **kwargs):
        # Torch 2.6 already selects local loading without a process group.
        if not no_dist or torch.distributed.is_initialized():
            raise ValueError("PSI checkpoint loading requires a single process")
        return original_load(*args, **kwargs)

    dynamic_module_utils.get_relative_import_files = relative_import_files
    dcp.load = load_local
    try:
        return AutoModel.from_pretrained(
            source, trust_remote_code=True, local_files_only=True, device=device
        )
    finally:
        dynamic_module_utils.get_relative_import_files = original_import_files
        dcp.load = original_load


def main(*, device="cuda:0", sampling_context=nullcontext):
    requests = read_requests(__doc__, image_only=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    predictor = load_predictor(config["checkpoint"], device)
    for request in requests:
        with Image.open(request["image"]) as source:
            first = source.convert("RGB").resize(
                (config["width"], config["height"]), Image.Resampling.BILINEAR
            )
        seed = request["seed"]
        torch.manual_seed(seed)
        np.random.seed(seed)
        frames = [first]
        with sampling_context(seed):
            for camera in config["trajectory"]:
                result = predictor.generate(
                    "rgb0,c01->rgb1", rgb0=frames[-1], c01=camera, **config["sampling"]
                )
                frames.append(result[0] if isinstance(result, tuple) else result)
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
