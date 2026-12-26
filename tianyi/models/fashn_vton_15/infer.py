"""Dress a person in a flat-lay garment using the FASHN v1.5 try-on pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

from fashn_human_parser import FashnHumanParser
from fashn_vton import TryOnPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


class TryOnWithLocalParser(TryOnPipeline):
    """Let the native try-on loader use the pinned human-parser snapshot."""

    def __init__(self, weights_dir, parser_dir, device="cuda"):
        self.parser_dir = parser_dir
        super().__init__(weights_dir=str(weights_dir), device=device)

    def _setup_hp_model(self):
        self.hp_model = FashnHumanParser(
            model_id=self.parser_dir, device=str(self.device)
        )


def load_pipeline(config, pipeline=TryOnWithLocalParser):
    parser_dir = snapshot_download(
        **config["parser"],
        allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
    )
    pose_dir = Path(snapshot_download(**config["pose"], allow_patterns=["*.onnx"]))
    with TemporaryDirectory() as directory:
        # The upstream initializer loads these three files together and keeps its sessions in memory.
        weights = Path(directory)
        (weights / "model.safetensors").symlink_to(
            hf_hub_download(**config["checkpoint"])
        )
        (weights / "dwpose").symlink_to(pose_dir, target_is_directory=True)
        return pipeline(weights, parser_dir)


def edit(pipe, request, sampling):
    person_path, garment_path = request["image"]
    with Image.open(person_path) as person, Image.open(garment_path) as garment:
        result = pipe(
            person_image=person.convert("RGB"),
            garment_image=garment.convert("RGB"),
            seed=request["seed"],
            **sampling,
        )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
        prompt_required=False,
    )
