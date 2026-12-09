"""Generate video with AnyFlow FAR Wan 1.3B on MetaX C500."""

import json
from pathlib import Path

import torch
from diffusers import (
    AnyFlowFARPipeline,
    AnyFlowFARTransformer3DModel,
    AutoencoderKLWan,
    FlowMapEulerDiscreteScheduler,
)
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, UMT5EncoderModel

from tianyi.models.video_diffusion import read_requests

CONFIG = Path(__file__).parents[3] / "models/anyflow_far_wan_13b/config.json"


def load_pipeline(config):
    checkpoint = snapshot_download(**config["checkpoint"])
    return AnyFlowFARPipeline(
        transformer=AnyFlowFARTransformer3DModel.from_pretrained(
            checkpoint, subfolder="transformer", torch_dtype=torch.float32
        ),
        vae=AutoencoderKLWan.from_pretrained(
            checkpoint, subfolder="vae", torch_dtype=torch.float32
        ),
        text_encoder=UMT5EncoderModel.from_pretrained(
            checkpoint, subfolder="text_encoder", torch_dtype=torch.bfloat16
        ),
        tokenizer=AutoTokenizer.from_pretrained(checkpoint, subfolder="tokenizer"),
        scheduler=FlowMapEulerDiscreteScheduler(num_train_timesteps=1000, shift=5),
    )


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    pipeline = load_pipeline(config)
    sampling = config["sampling"]
    # Encode on the CPU before offload moves the text encoder to the accelerator.
    with torch.inference_mode():
        embeddings = [
            pipeline.encode_prompt(
                prompt=row["prompt"],
                do_classifier_free_guidance=False,
                num_videos_per_prompt=1,
                max_sequence_length=sampling["max_sequence_length"],
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
            )[0]
            for row in requests
        ]
    pipeline.to("cuda:0")
    pipeline.enable_model_cpu_offload()
    for row, embedding in zip(requests, embeddings, strict=True):
        generator = torch.Generator(config["generator_device"]).manual_seed(row["seed"])
        with torch.inference_mode():
            frames = pipeline(
                prompt_embeds=embedding.to("cuda:0"), generator=generator, **sampling
            ).frames[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
