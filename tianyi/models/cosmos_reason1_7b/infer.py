"""Answer a question about a video with NVIDIA Cosmos Reason1."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

CONFIG = Path(__file__).with_name("config.json")


def load_model(config, device="cuda:0"):
    torch.set_num_threads(8)
    device = torch.device(device)
    backend = torch.get_device_module(device)
    backend.set_device(device)
    backend.set_per_process_memory_fraction(config["memory_fraction"], device=device)
    checkpoint = snapshot_download(**config["checkpoint"])
    model, loading_info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        checkpoint,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": str(device)},
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(loading_info.values()):
        raise ValueError(f"Incomplete Cosmos Reason1 checkpoint: {loading_info}")
    return model.eval(), AutoProcessor.from_pretrained(
        checkpoint, local_files_only=True
    )


def video_messages(system_prompt, prompt, video, fps):
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": str(video), "fps": fps},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def prepare_inputs(processor, messages, device="cuda:0"):
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    images, videos, options = process_vision_info(messages, return_video_kwargs=True)
    return processor(
        text=[prompt], images=images, videos=videos, return_tensors="pt", **options
    ).to(device)


@torch.inference_mode()
def generate(model, processor, inputs, *, seed, **sampling):
    torch.manual_seed(seed)
    torch.get_device_module(inputs.input_ids.device).manual_seed_all(seed)
    tokens = model.generate(**inputs, do_sample=True, **sampling)
    return processor.batch_decode(
        tokens[:, inputs.input_ids.shape[1] :],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]


def main(*, device="cuda:0", generate_fn=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    model, processor = load_model(config, device)
    messages = video_messages(
        "Answer the questions.", args.prompt, args.video.resolve(), config["fps"]
    )
    inputs = prepare_inputs(processor, messages, device)
    response = generate_fn(
        model, processor, inputs, seed=config["seed"], **config["sampling"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(response + "\n")


if __name__ == "__main__":
    main()
