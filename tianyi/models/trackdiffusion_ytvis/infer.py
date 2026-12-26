"""Generate text-only videos with the TrackDiffusion YTVIS ModelScope branch."""

import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL, PNDMScheduler
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from models.unet_3d_condition_gligen import UNet3DConditionModel
from pipelines.pipeline_text_to_video_synth import TextToVideoSDPipeline
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.video_diffusion import read_requests


def load_pipeline(config, device="cuda:0"):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    base = snapshot_download(**config["base"])
    clip = Path(snapshot_download(**config["clip"]))

    unet = UNet3DConditionModel.from_pretrained(
        checkpoint / "modelscope_ft/unet",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    vae = AutoencoderKL.from_pretrained(
        base,
        subfolder="vae",
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    # The archived SD 1.5 base used the OpenAI text encoder rounded to BF16 before conversion to FP16.
    text_encoder = CLIPTextModel.from_pretrained(
        clip, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(torch.float16)
    tokenizer = CLIPTokenizer(
        vocab_file=str(clip / "vocab.json"),
        merges_file=str(clip / "merges.txt"),
        model_max_length=77,
    )
    return TextToVideoSDPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=PNDMScheduler.from_config(config["scheduler"]),
    ).to(device)


@torch.inference_mode()
def main(*, device="cuda:0", prepare=None):
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config, device)
    if prepare:
        prepare(pipe)
    sampling = config["sampling"]
    frames, slots = sampling["num_frames"], config["track_slots"]
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        result = pipe(
            prompt=request["prompt"],
            generator=torch.Generator(device).manual_seed(request["seed"]),
            bbox_prompt=torch.zeros((frames, slots, 4), device=device),
            video_masks=torch.zeros((frames, slots), device=device),
            seg_phrases=[""] * (frames * slots),
            output_type="pil",
            **sampling,
        )
        export_to_video(result.frames, str(output))


if __name__ == "__main__":
    main()
