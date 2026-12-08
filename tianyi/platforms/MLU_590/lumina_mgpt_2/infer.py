"""Generate images with Lumina-mGPT-2.0's BF16 Jacobi sampler on two MLU590 cards."""

import os
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download, snapshot_download
from inference_solver import FlexARInferenceSolver
from jacobi_utils_static import renew_pipeline_sampler
from xllmx.util.misc import random_seed

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    if torch.mlu.device_count() != 2:
        raise RuntimeError("Lumina-mGPT-2.0 requires two visible MLU590 cards")

    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    torch.backends.cnnl.deterministic = False
    torch.backends.cnnl.benchmark = False
    torch.use_deterministic_algorithms(False)

    checkpoint = snapshot_download(**config["checkpoint"])
    os.environ["LUMINA_TOKENIZER"] = checkpoint
    os.environ["LUMINA_MOVQ_CHECKPOINT"] = hf_hub_download(**config["decoder"])

    device_map = dict.fromkeys(
        ("model.embed_tokens", "model.norm", "model.vqmodel", "lm_head"), 0
    )
    device_map.update({f"model.layers.{i}": i // 16 for i in range(32)})
    solver = FlexARInferenceSolver(
        model_path=checkpoint,
        precision="bf16",
        quant=False,
        sjd=True,
        device_map=device_map,
    )
    return renew_pipeline_sampler(
        solver,
        guidance_scale=config["sampling"]["guidance_scale"],
        image_top_k=config["sampling"]["image_top_k"],
        **config["jacobi"],
    )


@torch.no_grad()
def generate_image(
    solver, prompt, *, seed, width, height, guidance_scale, image_top_k, **sampling
):
    random_seed(seed)
    torch.mlu.manual_seed_all(seed)
    question = f"Generate an image of {width}x{height} according to the following prompt:\n{prompt}"
    logits = solver.create_logits_processor(cfg=guidance_scale, image_top_k=image_top_k)
    _, images = solver.generate(
        images=[], qas=[[question, None]], logits_processor=logits, **sampling
    )
    return images[0].convert("RGB")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/lumina_mgpt_2/config.json",
        __doc__,
        generate=generate_image,
    )
