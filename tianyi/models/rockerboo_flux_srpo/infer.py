"""Generate images with the rockerBOO FLUX.1-dev SRPO checkpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

from tianyi.models.flux_multi_gpu import load_pipeline_from_path
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = download_files(**config["base"])
    weights = hf_hub_download(**config["transformer"])
    with TemporaryDirectory() as directory:
        model = Path(directory)
        for component in base.iterdir():
            if component.name != "transformer":
                (model / component.name).symlink_to(component.resolve())
        transformer = model / "transformer"
        transformer.mkdir()
        (transformer / "config.json").symlink_to(
            (base / "transformer/config.json").resolve()
        )
        (transformer / "diffusion_pytorch_model.safetensors").symlink_to(
            Path(weights).resolve()
        )
        return load_pipeline_from_path(model, config)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
