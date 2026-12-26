"""Describe an image using LLaVA Llama 3 8B v1.1."""

from pathlib import Path

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

from tianyi.models.captioning import run_cli


def load(config, device="cuda:0", load_device=None):
    source = {"revision": config["revision"]}
    model = (
        LlavaForConditionalGeneration.from_pretrained(
            config["repo_id"],
            **source,
            device_map={"": load_device or device},
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
        )
        .to(device)
        .eval()
    )
    processor = AutoProcessor.from_pretrained(config["repo_id"], **source)
    # The release predates the processor fields for its 24 × 24 CLIP patch grid.
    processor.patch_size = model.config.vision_config.patch_size
    processor.vision_feature_select_strategy = (
        model.config.vision_feature_select_strategy
    )
    processor.num_additional_image_tokens = 1

    def caption(image, _path, prompt):
        text = f"<|start_header_id|>user<|end_header_id|>\n\n<image>\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        inputs = processor(text=text, images=image, return_tensors="pt").to(
            device, torch.float16
        )
        ids = model.generate(
            **inputs, max_new_tokens=512, do_sample=False, eos_token_id=[128001, 128009]
        )
        return processor.batch_decode(
            ids[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

    return caption


if __name__ == "__main__":
    run_cli(load, Path(__file__).with_name("config.json"), __doc__)
