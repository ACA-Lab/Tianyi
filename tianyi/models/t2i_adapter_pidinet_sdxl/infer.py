"""Generate an SDXL image conditioned on PiDiNet edges from a reference image."""

from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image
from tianyi_pidinet.pidi import PidiNetDetector

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.sdxl_t2i_adapter import load_pipeline


def load_components(config, device="cuda:0"):
    weights = Path(hf_hub_download(**config["edge_detector"]))
    detector = PidiNetDetector.from_pretrained(
        str(weights.parent), filename=weights.name, local_files_only=True
    ).to(device)
    return load_pipeline(config, device=device), detector


def generate(components, request, sampling):
    pipe, detector = components
    with Image.open(request["image"]) as reference:
        edges = detector(
            reference.convert("RGB"),
            detect_resolution=1024,
            image_resolution=1024,
            apply_filter=True,
            output_type="pil",
        )
    sample_image(pipe, request, sampling, edges.convert("RGB"), generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_components, generate, Path(__file__).with_name("config.json"), __doc__)
