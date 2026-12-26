"""Generate a video from a prompt and a reference image with BindWeave."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageSequence
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from tianyi.models.comfy_video import comfy_server, prepare_workspace, save_output
from tianyi.models.video_diffusion import read_requests, write_video


@torch.inference_mode()
def save_features(work, requests, negative, qwen, size, device):
    source = snapshot_download(**qwen)
    processor = AutoProcessor.from_pretrained(source, local_files_only=True)
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            source,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .eval()
        .to(device)
    )
    for index, request in enumerate(requests):
        with Image.open(request["image"]) as reference:
            image = reference.convert("RGB")
        image.resize(size, Image.Resampling.LANCZOS).save(work / f"{index}.png")
        qwen_image = image.resize((int(image.width * 0.75), int(image.height * 0.75)))
        for polarity, prompt in (
            ("positive", request["prompt"]),
            ("negative", negative),
        ):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": qwen_image},
                    ],
                }
            ]
            chat = processor.apply_chat_template(
                [messages], tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=chat, images=[qwen_image], padding=True, return_tensors="pt"
            ).to(device)
            hidden_states = model(
                **inputs, output_hidden_states=True, use_cache=False
            ).hidden_states
            torch.save(hidden_states[-1].cpu(), work / f"{index}-{polarity}.pt")
            del hidden_states


def main(*, device="cuda:0", prepare_server=None):
    requests = read_requests(__doc__, image_conditioned=True)
    model_dir = Path(__file__).resolve().parent
    config = json.loads((model_dir / "config.json").read_text())
    graph = json.loads((model_dir / "workflow.json").read_text())
    video = graph["6"]["inputs"]
    fps = graph["17"]["inputs"]["fps"]

    def encode_webp(files, output):
        with Image.open(files[0]) as clip:
            write_video(ImageSequence.Iterator(clip), output, fps)

    with TemporaryDirectory(prefix="bindweave-") as tmp:
        work = Path(tmp)
        prepare_workspace(
            work,
            config["models"],
            custom_nodes=[
                "/opt/tianyi/bindweave/plugins",
                model_dir / "custom_nodes",
            ],
        )
        save_features(
            work / "input",
            requests,
            graph["11"]["inputs"]["text"],
            config["qwen"],
            (video["width"], video["height"]),
            device,
        )
        if prepare_server:
            prepare_server(work, config)
        else:
            torch.cuda.empty_cache()
        with comfy_server(work, config["server_args"]) as server:
            for index, request in enumerate(requests):
                graph["4"]["inputs"]["image"] = f"{index}.png"
                graph["10"]["inputs"]["text"] = request["prompt"]
                graph["15"]["inputs"]["seed"] = request["seed"]
                graph["18"]["inputs"]["feature_path"] = f"{index}-positive.pt"
                graph["19"]["inputs"]["feature_path"] = f"{index}-negative.pt"
                save_output(
                    server,
                    work,
                    graph,
                    request["output"],
                    save_node="17",
                    encode=encode_webp,
                )


if __name__ == "__main__":
    main()
