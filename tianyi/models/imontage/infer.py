import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v3 as imageio
import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests

SIZE = 768


def load_sampler(root, checkpoint, *, accelerator=torch.cuda, backend="nccl"):
    # The author resolves component paths when importing the sampler.
    os.environ["MODEL_BASE"] = str(root)
    from fastvideo.models.hunyuan.inference import HunyuanVideoSampler
    from fastvideo.utils.parallel_states import initialize_sequence_parallel_state

    accelerator.set_device(0)
    dist.init_process_group(backend=backend)
    initialize_sequence_parallel_state(1)
    args = argparse.Namespace(
        model="HYVideo-T/2-cfgdistill",
        dit_weight=checkpoint,
        load_key="module",
        latent_channels=16,
        precision="bf16",
        enable_torch_compile=False,
        reproduce=False,
        disable_autocast=False,
        use_cpu_offload=True,
        vae="884-16c-hy",
        vae_precision="fp16",
        vae_tiling=True,
        vae_sp=False,
        text_encoder="llm",
        text_encoder_precision="fp16",
        text_len=256,
        tokenizer="llm",
        prompt_template="dit-llm-encode",
        prompt_template_video="dit-llm-encode-video",
        hidden_state_skip_layer=2,
        apply_final_norm=False,
        text_encoder_2="clipL",
        text_encoder_precision_2="fp16",
        text_len_2=77,
        tokenizer_2="clipL",
        denoise_type="flow",
        flow_reverse=True,
        flow_shift=7,
        flow_solver="euler",
    )
    return HunyuanVideoSampler.from_pretrained(root, args=args)


def generate(sampler, requests):
    for row in requests:
        prompt = (
            "Please output 1 images according to the instruction: Generate an image of "
            f"{SIZE}x{SIZE} according to the following prompt: {row['prompt']}"
        )
        image = sampler.predict(
            prompt=prompt,
            video=[],
            height=SIZE,
            width=SIZE,
            video_length=1,
            seed=row["seed"],
            negative_prompt=None,
            infer_steps=50,
            guidance_scale=6.0,
            num_videos_per_prompt=1,
            flow_shift=7,
            batch_size=1,
            embedded_guidance_scale=1.0,
            media_type="image",
            output_num=1,
        )["samples"][0].squeeze(0)
        pixels = (image * 255).to(torch.uint8).cpu().permute(1, 2, 0).numpy()
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(output, pixels)


def main(sampler_loader=load_sampler):
    requests = read_requests("Generate images with iMontage's text-to-image mode.")
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = Path(snapshot_download(**config["base"]))
    checkpoint = hf_hub_download(**config["transformer"])
    with TemporaryDirectory(prefix="imontage-") as directory:
        root = Path(directory)
        (root / "hunyuan-video-i2v-720p").symlink_to(base / "hunyuan-video-t2v-720p")
        for name in ("text_encoder", "text_encoder_2"):
            (root / name).symlink_to(base / name)
        sampler = sampler_loader(root, checkpoint)
        try:
            generate(sampler, requests)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
