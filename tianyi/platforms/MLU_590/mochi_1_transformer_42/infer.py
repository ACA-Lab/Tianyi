"""Generate video with Mochi 1 Transformer 42 on MLU590."""

import json
import sys
import warnings
from pathlib import Path

from tianyi.models.video_diffusion import read_requests

MODEL = Path(__file__).resolve().parents[3] / "models/mochi_1_transformer_42"


def main():
    requests = read_requests(__doc__)
    for backend in ("deepspeed", "transformer_engine", "xformers", "flash_attn"):
        sys.modules[backend] = None

    import torch
    from diffusers.utils import export_to_video

    from tianyi.models.mochi_1_transformer_42.infer import load_pipeline
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(8)
    set_precision()
    config = json.loads((MODEL / "config.json").read_text())
    sampling = {**config["sampling"], "max_sequence_length": 256}
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error",
            message=r"The operator .* is not currently supported on the MLU backend.*",
        )
        pipe = load_pipeline(config).to("mlu:0")
        with torch.inference_mode():
            for request in requests:
                generator = torch.Generator(config["generator_device"]).manual_seed(
                    request["seed"]
                )
                frames = pipe(
                    prompt=request["prompt"], generator=generator, **sampling
                ).frames[0]
                output = Path(request["output"])
                output.parent.mkdir(parents=True, exist_ok=True)
                export_to_video(
                    [frame.convert("RGB") for frame in frames],
                    str(output),
                    fps=config["fps"],
                )


if __name__ == "__main__":
    main()
