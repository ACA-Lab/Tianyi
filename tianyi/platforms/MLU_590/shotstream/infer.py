"""Generate ShotStream videos on MLU590 with the original four-step sampler."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/shotstream/config.json"


def main():
    import torch

    requests = read_requests(__doc__)
    for request in requests:
        request["output"] = Path(request["output"]).resolve()
    for backend in ("flash_attn", "flash_attn_interface", "transformer_engine"):
        sys.modules[backend] = None

    set_precision()
    torch.mlu.set_device(0)
    from tianyi.models.shotstream.infer import generate, load_pipeline

    config = json.loads(CONFIG.read_text())
    # The merged checkpoint replaces all generator weights.
    config["base"]["allow_patterns"].remove("diffusion_pytorch_model.safetensors")
    with TemporaryDirectory(prefix="shotstream-") as workspace, torch.no_grad():
        pipeline = load_pipeline(config, Path(workspace), device=torch.device("mlu:0"))
        for request in requests:
            generate(pipeline, request, config["sampling"]["num_frames"], config["fps"])


if __name__ == "__main__":
    main()
