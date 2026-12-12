"""Edit images with the original Qwen2VL-Flux variation pipeline."""

from functools import wraps
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


def offload_encoder(encode, encoder, device):
    @wraps(encode)
    def run(*args, **kwargs):
        encoder.to(device)
        try:
            return encode(*args, **kwargs)
        finally:
            encoder.to("cpu")
            torch.get_device_module(device).empty_cache()

    return run


def load_pipeline(config, *, device="cuda:0"):
    from model import MODEL_PATHS, FluxModel

    checkpoint = Path(
        snapshot_download(**config["model"], allow_patterns=["flux/*", "qwen2-vl/*"])
    )
    MODEL_PATHS.update(
        flux=str(checkpoint / "flux"), qwen2vl=str(checkpoint / "qwen2-vl")
    )
    torch.manual_seed(42)
    model = FluxModel(device="cpu")
    model.device = torch.device(device)
    model.connector.to(model.device)
    model.t5_context_embedder.to(model.device)
    model.compute_text_embeddings = offload_encoder(
        model.compute_text_embeddings, model.text_encoder, model.device
    )
    model.compute_t5_text_embeddings = offload_encoder(
        model.compute_t5_text_embeddings, model.text_encoder_two, model.device
    )
    model.process_image = offload_encoder(
        model.process_image, model.qwen2vl, model.device
    )
    return model


@torch.inference_mode()
def edit(model, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    torch.manual_seed(request["seed"])
    result = model.generate(image, prompt=request["prompt"], **sampling)[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
