"""Edit one RGB reference with FLUX.2 dev NF4 on Ascend 910B."""

import json
from pathlib import Path

import torch
from accelerate import cpu_offload
from diffusers import Flux2Pipeline
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import read_requests
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux2 import RotaryEmbedding

from .nf4 import components

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/flux2_dev_bnb_4bit_edit/config.json"
)


class Pipeline(Flux2Pipeline):
    @property
    def _execution_device(self):
        return torch.device("npu:0")


def load_pipeline(config, prompts):
    path = Path(
        snapshot_download(
            config["repo_id"],
            revision=config["revision"],
            allow_patterns=[
                "model_index.json",
                "scheduler/*",
                "text_encoder/*",
                "tokenizer/*",
                "transformer/*",
                "vae/*",
            ],
        )
    )
    pipe = Pipeline.from_pretrained(
        path, torch_dtype=torch.bfloat16, **components(path)
    )
    device = pipe._execution_device
    pipe.text_encoder.to(device)
    embeddings = [
        pipe.encode_prompt(
            prompt=prompt,
            device=device,
            max_sequence_length=512,
            text_encoder_out_layers=(10, 20, 30),
        )[0].cpu()
        for prompt in prompts
    ]
    pipe.text_encoder.to("cpu")
    torch.npu.empty_cache()
    pipe.vae.to(device)
    for name, child in pipe.transformer.named_children():
        if name != "single_transformer_blocks":
            child.to(device)
    blocks = pipe.transformer.single_transformer_blocks
    for block in blocks[:-16]:
        block.to(device)
    for block in blocks[-16:]:
        cpu_offload(block, execution_device=device)
    pipe.transformer.pos_embed = RotaryEmbedding(pipe.transformer.pos_embed)
    return pipe, embeddings


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    use_fp32()
    torch.set_num_threads(8)
    pipe, embeddings = load_pipeline(config, [row["prompt"] for row in requests])
    with cpu_generator():
        for row, embedding in zip(requests, embeddings, strict=True):
            with Image.open(row["image"]) as source:
                image = source.convert("RGB")
            result = pipe(
                prompt_embeds=embedding.to(pipe._execution_device),
                image=[image],
                generator=torch.Generator("cpu").manual_seed(row["seed"]),
                **config["sampling"],
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            result.images[0].save(output)


if __name__ == "__main__":
    main()
