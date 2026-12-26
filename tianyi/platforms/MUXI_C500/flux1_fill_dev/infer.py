"""Edit an image with the original FLUX.1 Fill checkpoint on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.image_to_image import run_cli


def load_clip(repo, revision):
    tokenizer = CLIPTokenizer.from_pretrained(
        repo, revision=revision, subfolder="tokenizer"
    )
    encoder = CLIPTextModel.from_pretrained(
        repo,
        revision=revision,
        subfolder="text_encoder",
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
    ).eval()
    return partial(clip_pool, tokenizer, encoder)


@torch.inference_mode()
def clip_pool(tokenizer, encoder, prompt):
    tokens = tokenizer(
        [prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids
    threads = torch.get_num_threads()
    torch.set_num_threads(8)
    try:
        return encoder(tokens, output_hidden_states=False).pooler_output.to(
            torch.bfloat16
        )
    finally:
        torch.set_num_threads(threads)


def generate(pipe, encode_clip, *, prompt, **kwargs):
    pooled = encode_clip(prompt).to("cuda:0")
    transformer = pipe.transformer
    forward = transformer.forward

    def forward_with_cpu_clip(**inputs):
        inputs["pooled_projections"] = pooled
        return forward(**inputs)

    transformer.forward = forward_with_cpu_clip
    try:
        return pipe(prompt=prompt, **kwargs)
    finally:
        transformer.forward = forward


def main():
    from diffusers.utils import import_utils

    # The MACA FlashAttention wheel lacks the wrapper symbols Diffusers 0.36 imports.
    import_utils._flash_attn_available = False
    from tianyi.models.flux1_fill_dev import infer

    def load_pipeline(config):
        pipe = infer.load_pipeline(config)
        encode_clip = load_clip(config["repo_id"], config["revision"])
        return partial(generate, pipe, encode_clip)

    run_cli(
        load_pipeline,
        partial(infer.edit_full_frame, generator_device="cpu", mask_mode="RGB"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
