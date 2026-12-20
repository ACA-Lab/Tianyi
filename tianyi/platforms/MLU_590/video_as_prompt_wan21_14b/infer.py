"""Generate image-conditioned motion with Video-As-Prompt Wan2.1-14B on MLU590."""

from pathlib import Path

from tianyi.models.video_as_prompt import run_cli


def load_pipeline(checkpoint):
    import torch
    import torch_mlu  # noqa: F401
    from accelerate import cpu_offload
    from diffusers import (
        AutoencoderKLWan,
        WanImageToVideoMOTPipeline,
        WanTransformer3DMOTModel,
    )
    from transformers import CLIPVisionModel

    device = torch.device("mlu:0")
    torch.mlu.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True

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
    transformer.enable_group_offload(
        onload_device=device,
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=1,
        use_stream=True,
    )
    for component in (pipe.text_encoder, pipe.image_encoder, pipe.vae):
        cpu_offload(component, execution_device=device)
    return torch.inference_mode()(pipe.__call__)


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/video_as_prompt_wan21_14b/config.json"
    )
    run_cli(config, load_pipeline, device_type="mlu")
