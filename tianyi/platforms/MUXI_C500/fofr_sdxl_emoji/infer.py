"""Generate emoji with fofr's SDXL LoRA and both learned tokens on MetaX C500."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.diffusion_lora import _load_base
from tianyi.models.fofr_sdxl_emoji import infer
from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MUXI_C500.svenn_sdxl_emoji.infer import unet_key


@torch.no_grad()
def load_pipeline(config):
    pipe, _ = _load_base(config)
    pipe.to("cuda:0")
    repo = config["lora"]
    weights = load_file(hf_hub_download(**repo))
    pipe.load_lora_weights(
        {unet_key(name): weight for name, weight in weights.items()},
        adapter_name="emoji",
    )
    pipe.set_adapters("emoji", adapter_weights=0.8)

    path = hf_hub_download(repo["repo_id"], "embeddings.pti", revision=repo["revision"])
    embeddings = load_file(path)
    tokens = ["<s0>", "<s1>"]
    encoders = (pipe.text_encoder, pipe.text_encoder_2)
    for i, (encoder, tokenizer) in enumerate(
        zip(encoders, (pipe.tokenizer, pipe.tokenizer_2))
    ):
        tokenizer.add_special_tokens({"additional_special_tokens": tokens})
        table = encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        table.weight[tokenizer.convert_tokens_to_ids(tokens)] = embeddings[
            f"text_encoders_{i}"
        ].to(table.weight)
    return pipe


def generate_emoji(pipe, prompt, **sampling):
    subject = prompt.removeprefix("a photo of ")
    return generate_image(pipe, f"A <s0><s1> emoji of {subject}", **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate_emoji,
    )
