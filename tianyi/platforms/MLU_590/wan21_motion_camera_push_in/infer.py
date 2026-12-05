"""Run the Wan2.1 camera push-in workflow on MLU590."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch_mlu  # noqa: F401

from tianyi.models.comfy_video import image_requests, prepare_workspace

MODEL = Path(__file__).resolve().parents[3] / "models" / "wan21_motion_camera_push_in"
FFMPEG = "/opt/tianyi/ffmpeg42/bin/ffmpeg"


def write_video(images, settings, output):
    frames = images.detach().float().cpu().numpy()
    height, width = frames.shape[1:3]
    rgb16 = np.round(np.clip(frames, 0, 1) * 65535).astype("<u2")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        video = Path(directory) / "video.mp4"
        subprocess.run(
            [
                FFMPEG,
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb48le",
                "-s",
                f"{width}x{height}",
                "-r",
                str(settings["frame_rate"]),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "22",
                "-crf",
                str(settings["crf"]),
                "-pix_fmt",
                settings["pix_fmt"],
                str(video),
            ],
            input=rgb16.tobytes(),
            check=True,
        )
        video.replace(output)


@torch.inference_mode()
def generate(graph, prefix, request):
    import comfy.model_management as mm
    import folder_paths
    import nodes
    from comfy_extras import nodes_model_advanced, nodes_wan

    def inputs(node):
        return graph[node]["inputs"]

    cpu = torch.device("cpu")
    model = nodes.UNETLoader().load_unet(**inputs("37"))[0]
    model.offload_device = cpu
    for node in ("4", "317"):
        lora = inputs(node)
        model = nodes.LoraLoaderModelOnly().load_lora_model_only(
            model, lora["lora_name"], lora["strength_model"]
        )[0]
    model = nodes_model_advanced.ModelSamplingSD3().patch(model, inputs("54")["shift"])[
        0
    ]

    clip = nodes.CLIPLoader().load_clip(**inputs("38"))[0]
    clip.patcher.offload_device = cpu
    encode = nodes.CLIPTextEncode().encode
    positive = encode(clip, prefix + request["prompt"])[0]
    negative = encode(clip, inputs("7")["text"])[0]

    vae = nodes.VAELoader().load_vae(**inputs("39"))[0]
    vae.patcher.offload_device = cpu
    if vae.vae_dtype != torch.bfloat16:
        raise RuntimeError(f"Wan VAE requires bfloat16, got {vae.vae_dtype}")
    vision = nodes.CLIPVisionLoader().load_clip(**inputs("49"))[0]
    vision.patcher.offload_device = cpu
    source = Path(request["image"]).resolve()
    folder_paths.set_input_directory(str(source.parent))
    image = nodes.LoadImage().load_image(source.name)[0]
    resize = {key: value for key, value in inputs("330").items() if key != "image"}
    scaled = nodes.ImageScale().upscale(image, **resize)[0]
    clip_image = nodes.CLIPVisionEncode().encode(vision, scaled, inputs("51")["crop"])[
        0
    ]
    size = {
        key: inputs("50")[key] for key in ("width", "height", "length", "batch_size")
    }
    positive, negative, latent = nodes_wan.WanImageToVideo.execute(
        positive,
        negative,
        vae,
        **size,
        start_image=scaled,
        clip_vision_output=clip_image,
    ).result

    # Release inactive conditioners before sampling and the transformer before decoding.
    mm.unload_all_models()
    mm.soft_empty_cache()
    sampler = inputs("3")
    samples = nodes.KSampler().sample(
        model,
        request["seed"],
        sampler["steps"],
        sampler["cfg"],
        sampler["sampler_name"],
        sampler["scheduler"],
        positive,
        negative,
        latent,
        denoise=sampler["denoise"],
    )[0]
    mm.unload_all_models()
    mm.soft_empty_cache()
    return nodes.VAEDecode().decode(vae, samples)[0]


def main():
    requests = image_requests(__doc__)
    config = json.loads((MODEL / "config.json").read_text())
    graph = json.loads((MODEL / "workflow.json").read_text())
    torch.backends.cnnl.allow_tf32 = False
    torch.backends.mlu.matmul.allow_tf32 = False
    sys.argv[1:] = [
        "--gpu-only",
        "--use-pytorch-cross-attention",
        "--disable-xformers",
        "--disable-async-offload",
        "--preview-method",
        "none",
    ]
    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.model_management as mm
    import folder_paths

    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        prepare_workspace(workspace, config["models"])
        for folder in {spec["folder"] for spec in config["models"]}:
            folder_paths.add_model_folder_path(
                folder, str(workspace / "models" / folder), is_default=True
            )
        for request in requests:
            frames = generate(graph, config["prompt_prefix"], request)
            mm.unload_all_models()
            mm.soft_empty_cache()
            write_video(frames, graph["30"]["inputs"], request["output"])
            del frames


if __name__ == "__main__":
    main()
