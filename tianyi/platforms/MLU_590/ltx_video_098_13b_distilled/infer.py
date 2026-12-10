"""Animate a reference image with LTX-Video 0.9.8 13B Distilled on MLU590."""

import asyncio
import json
import multiprocessing
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.comfy_video import image_requests, prepare_workspace


def generate_one(work, graph, request):
    for optional in ("deepspeed", "flash_attn", "transformer_engine", "xformers"):
        sys.modules[optional] = None
    warnings.filterwarnings(
        "error",
        message=r"The operator .* is not currently supported on the MLU backend.*",
    )

    import comfy.options

    frontend = work / "web"
    frontend.mkdir(exist_ok=True)
    sys.argv[1:] = [
        "--front-end-root",
        str(frontend),
        "--database-url",
        f"sqlite:///{work}/user/comfyui.db",
    ]
    comfy.options.enable_args_parsing()

    from tianyi.models.ltx_video_098 import generate
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision(convolution_tf32=False)
    asyncio.run(generate(work, graph, [request]))


def main():
    requests = image_requests(__doc__)
    model = Path(__file__).resolve().parents[3] / "models/ltx_video_098_13b_distilled"
    config = json.loads((model / "config.json").read_text())
    graph = json.loads((model / "workflow.json").read_text())
    context = multiprocessing.get_context("spawn")
    for request in requests:
        with TemporaryDirectory(prefix="ltx098-", dir="/outputs") as directory:
            work = Path(directory)
            prepare_workspace(work, config["models"])
            process = context.Process(target=generate_one, args=(work, graph, request))
            process.start()
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(
                    f"LTX failed for {request['output']} ({process.exitcode})"
                )


if __name__ == "__main__":
    main()
