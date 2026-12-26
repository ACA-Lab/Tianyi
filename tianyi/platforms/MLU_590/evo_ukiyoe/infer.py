"""Run Evo-Ukiyoe v1 on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.evo_ukiyoe.infer import load_pipeline as load_evo_pipeline
from tianyi.models.text_to_image import run_cli

DEVICE = "mlu:0"


def load_pipeline(config):
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    pipe = load_evo_pipeline(config, device="cpu")
    pipe.enable_model_cpu_offload(device=DEVICE)
    pipe.enable_vae_slicing()
    return pipe


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, negative_prompt, **sampling):
    embeddings, negative, _, _ = pipe.encode_prompt(
        prompt=prompt, negative_prompt=negative_prompt, device=DEVICE
    )
    tokenizer = pipe.tokenizer_2
    tokens = tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    pooled = pipe.text_encoder_2(tokens.input_ids.to(DEVICE)).text_embeds
    return pipe(
        prompt_embeds=embeddings,
        negative_prompt_embeds=negative,
        pooled_prompt_embeds=pooled,
        negative_pooled_prompt_embeds=torch.zeros_like(pooled),
        generator=torch.Generator(device=generator_device).manual_seed(seed),
        height=1024,
        width=1024,
        **sampling,
    ).images[0]


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline, models / "evo_ukiyoe" / "config.json", __doc__, generate=generate
    )
