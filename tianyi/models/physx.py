"""Image conditioning and VLM conversations for the PhysX geometry models."""

import random

import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def seed_generation(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


def foreground_image(path):
    with Image.open(path) as original:
        rgb = np.asarray(original.convert("RGB"))
    alpha = (rgb < 250).any(axis=2).astype(np.uint8) * 255
    return Image.fromarray(np.dstack([rgb, alpha]))


def load_vlm(checkpoint, processor_config, *, device_map="auto", **processor_options):
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=device_map,
    ).eval()
    processor = AutoProcessor.from_pretrained(
        processor_config["repo_id"],
        revision=processor_config["revision"],
        min_pixels=65536,
        max_pixels=262144,
        **processor_options,
    )
    image_processor = processor.image_processor
    image_processor.min_pixels = image_processor.size["shortest_edge"] = 65536
    image_processor.max_pixels = image_processor.size["longest_edge"] = 262144
    return model, processor


def image_query(image, prompt):
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image.resize((512, 512), Image.Resampling.LANCZOS).convert(
                        "RGB"
                    ),
                },
                {"type": "text", "text": prompt},
            ],
        }
    ]


@torch.inference_mode()
def respond(vlm, messages, **generation):
    model, processor = vlm
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    images, videos = process_vision_info(messages)
    batch = processor(
        text=[text], images=images, videos=videos, padding=True, return_tensors="pt"
    ).to(model.device)
    ids = model.generate(**batch, do_sample=False, **generation)
    return processor.batch_decode(
        ids[:, batch.input_ids.shape[1] :],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]


def part_query(messages, overview, question):
    return [
        *messages,
        {"role": "assistant", "content": [{"type": "text", "text": overview}]},
        {"role": "user", "content": [{"type": "text", "text": question}]},
    ]


def mesh_arrays(result):
    mesh = result["mesh"][0]
    return mesh.vertices.detach().cpu().numpy(), mesh.faces.detach().cpu().numpy()
