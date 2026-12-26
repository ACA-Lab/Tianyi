"""Generate images with Diroverflo FLUX.2 Klein 9B LoRA on Ascend 910B."""

from functools import partial
from pathlib import Path

from tianyi.models.diroverflo_flux_klein_9b.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.klein import load

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/diroverflo_flux_klein_9b/config.json"
    )
    with cpu_generator():
        run_cli(partial(load, loader=load_pipeline), config, __doc__)
