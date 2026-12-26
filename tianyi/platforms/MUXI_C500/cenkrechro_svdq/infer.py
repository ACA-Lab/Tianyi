"""Generate 1024 × 1024 images with CenKreChro V2.3 INT4 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.platforms.MUXI_C500.cenkrechro_svdq.backend import install


def request_inputs(request):
    if "initial_noise" not in request:
        return {}
    noise = torch.load(request["initial_noise"], map_location="cpu", weights_only=True)
    return {"latents": noise}


if __name__ == "__main__":
    install()
    from tianyi.models.cenkrechro_svdq import infer

    infer.run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        request_inputs=request_inputs,
    )
