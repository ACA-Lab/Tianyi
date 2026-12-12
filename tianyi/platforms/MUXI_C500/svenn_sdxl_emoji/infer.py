"""Generate an emoji with SvenN's SDXL adapter on MetaX C500."""

from pathlib import Path

import torch
from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.svenn_sdxl_emoji import infer
from tianyi.models.text_to_image import generate_image, run_cli


def unet_key(name):
    # The published LoRA uses the old Diffusers attention processor names.
    name = name.replace(".processor.", ".").replace("to_out_lora", "to_out.0_lora")
    name = name.replace("_lora.down.", ".lora_A.").replace("_lora.up.", ".lora_B.")
    return f"unet.{name}"


@torch.no_grad()
def load_embeddings(pipe, embeddings):
    tokens = ["<s0>", "<s1>"]
    encoders = (pipe.text_encoder, pipe.text_encoder_2)
    for i, (encoder, tokenizer) in enumerate(
        zip(encoders, (pipe.tokenizer, pipe.tokenizer_2))
    ):
        tokenizer.add_tokens(tokens)
        table = encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        table.weight[tokenizer.convert_tokens_to_ids(tokens)] = embeddings[
            f"text_encoders_{i}"
        ].to(table.weight)


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        revision="462165984030d82259a11f4367a4eed129e94a7b",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to("cuda:0")
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    weights = load_file(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(
        {unet_key(name): weight for name, weight in weights.items()},
        adapter_name="sdxl_emoji",
    )
    pipe.set_adapters(["sdxl_emoji"], adapter_weights=[0.8])
    repo = config["lora"]
    path = hf_hub_download(repo["repo_id"], "embeddings.pti", revision=repo["revision"])
    load_embeddings(pipe, load_file(path))
    return pipe


def generate_emoji(pipe, prompt, **sampling):
    subject = prompt.removeprefix("a photo of ")
    return generate_image(
        pipe, f"An <s0><s1> emoji of {subject}", negative_prompt="", **sampling
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate_emoji,
    )
