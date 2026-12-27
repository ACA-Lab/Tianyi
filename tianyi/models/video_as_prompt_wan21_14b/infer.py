"""Generate image-conditioned motion with Video-As-Prompt Wan2.1-14B."""

from pathlib import Path

from tianyi.models.video_as_prompt import run_cli


def load_pipeline(checkpoint, *, device="cuda:0", block_offload=True):
    import torch
    from accelerate import cpu_offload
    from diffusers import (
        AutoencoderKLWan,
        WanImageToVideoMOTPipeline,
        WanTransformer3DMOTModel,
    )
    from transformers import CLIPVisionModel

    image_encoder = CLIPVisionModel.from_pretrained(
        checkpoint, subfolder="image_encoder", torch_dtype=torch.float32
    )
    vae = AutoencoderKLWan.from_pretrained(
        checkpoint, subfolder="vae", torch_dtype=torch.float32
    )
    transformer = WanTransformer3DMOTModel.from_pretrained(
        checkpoint, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    pipe = WanImageToVideoMOTPipeline.from_pretrained(
        checkpoint,
        vae=vae,
        image_encoder=image_encoder,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
    )
    device = torch.device(device)
    if block_offload:
        transformer.enable_group_offload(
            onload_device=device,
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=True,
        )
    else:
        transformer.to(device)
    for component in (pipe.text_encoder, pipe.image_encoder, pipe.vae):
        cpu_offload(component, execution_device=device)
    return pipe


if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), load_pipeline)
