"""Generate with HiDream-I1-Dev on three A100s."""

import json
from functools import partial
from pathlib import Path

import torch
from accelerate import cpu_offload_with_hook, dispatch_model
from accelerate.utils import send_to_device
from diffusers import HiDreamImagePipeline
from huggingface_hub import snapshot_download
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests


class ThreeGPUHiDream(HiDreamImagePipeline):
    @property
    def _execution_device(self):
        return torch.device("cuda:0")


def offload_encoder(hook, module, args, output):
    hook.offload()


def gather_block_output(module, args, output):
    return send_to_device(output, torch.device("cuda:0"))


def load_pipeline(config):
    torch.set_num_threads(8)
    llama = snapshot_download(**config["llama"])
    text_encoder = LlamaForCausalLM.from_pretrained(
        llama,
        torch_dtype=torch.bfloat16,
        output_hidden_states=True,
        output_attentions=True,
        local_files_only=True,
    )
    pipe = ThreeGPUHiDream.from_pretrained(
        download_files(**config["checkpoint"]),
        torch_dtype=torch.bfloat16,
        text_encoder_4=text_encoder,
        tokenizer_4=PreTrainedTokenizerFast.from_pretrained(
            llama, local_files_only=True, use_fast=False
        ),
        local_files_only=True,
    )
    for encoder in (
        pipe.text_encoder,
        pipe.text_encoder_2,
        pipe.text_encoder_3,
        pipe.text_encoder_4,
    ):
        _, hook = cpu_offload_with_hook(encoder, execution_device="cuda:2")
        encoder.register_forward_hook(partial(offload_encoder, hook))

    for blocks in (
        pipe.transformer.double_stream_blocks,
        pipe.transformer.single_stream_blocks,
    ):
        for block in blocks:
            block.register_forward_hook(gather_block_output)
    pipe.transformer = dispatch_model(
        pipe.transformer,
        device_map=config["transformer_device_map"],
        main_device=0,
        force_hooks=True,
    )
    pipe.vae, _ = cpu_offload_with_hook(pipe.vae, execution_device="cuda:0")
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config)
    for request in requests:
        encoded = pipe.encode_prompt(
            prompt=request["prompt"],
            do_classifier_free_guidance=False,
            device=torch.device("cuda:2"),
            dtype=torch.bfloat16,
            max_sequence_length=128,
        )
        t5, _, llama, _, pooled, _ = (
            value.to("cuda:0") if torch.is_tensor(value) else value for value in encoded
        )
        generator = torch.Generator(device="cuda:0").manual_seed(request["seed"])
        image = pipe(
            prompt_embeds_t5=t5,
            prompt_embeds_llama3=llama,
            pooled_prompt_embeds=pooled,
            generator=generator,
            **config["sampling"],
        ).images[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
