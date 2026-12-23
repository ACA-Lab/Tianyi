"""Generate illustrations with Emi on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    import torch

    from tianyi.models.emi.infer import load_pipeline as load_emi

    torch.backends.cnnl.allow_tf32 = False
    return load_emi(config, device="mlu:0")


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/emi"
    run_cli(load_pipeline, model / "config.json", __doc__)
