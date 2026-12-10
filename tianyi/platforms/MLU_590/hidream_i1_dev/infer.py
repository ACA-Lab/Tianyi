"""Generate HiDream-I1-Dev images on three MLU590 cards."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision

DENOISE_DEVICE = torch.device("mlu:0")
TEXT_DEVICE = torch.device("mlu:2")
ENCODERS = ("text_encoder", "text_encoder_2", "text_encoder_3", "text_encoder_4")


def load_pipeline(config):
    # Keep the native T5 layer norm and attention backend used by HiDream.
    for package in ("apex", "deepspeed", "transformer_engine"):
        sys.modules[package] = None

    import diffusers.utils
    from diffusers.utils import import_utils

    import_utils._peft_available = False
    import_utils._xformers_available = False
    diffusers.utils.USE_PEFT_BACKEND = False

    from accelerate import cpu_offload_with_hook, dispatch_model
    from accelerate.utils import send_to_device
    from diffusers import AutoencoderKL, HiDreamImagePipeline
    from diffusers.models.transformers import transformer_hidream_image
    from transformers import (
        CLIPTextModelWithProjection,
        LlamaForCausalLM,
        PreTrainedTokenizerFast,
        T5EncoderModel,
    )

    class ThreeMLUHiDream(HiDreamImagePipeline):
        @property
        def _execution_device(self):
            return DENOISE_DEVICE

    original_rope = transformer_hidream_image.rope

    def cpu_rope(positions, dim, theta):
        return original_rope(positions.cpu(), dim, theta).to(positions.device)

    transformer_hidream_image.rope = cpu_rope
    base = download_files(**config["checkpoint"])
    llama = snapshot_download(**config["llama"])
    components = {}
    for name, model_class in (
        ("text_encoder", CLIPTextModelWithProjection),
        ("text_encoder_2", CLIPTextModelWithProjection),
        ("text_encoder_3", T5EncoderModel),
        ("text_encoder_4", LlamaForCausalLM),
        ("transformer", transformer_hidream_image.HiDreamImageTransformer2DModel),
        ("vae", AutoencoderKL),
    ):
        options = {"output_hidden_states": True, "output_attentions": True}
        component, loading = model_class.from_pretrained(
            llama if name == "text_encoder_4" else base / name,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            output_loading_info=True,
            **(options if name == "text_encoder_4" else {}),
        )
        if any(
            loading.get(key)
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ):
            raise RuntimeError(
                f"Failed to load {name} from the pinned checkpoint: {loading}"
            )
        components[name] = component

    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        llama, local_files_only=True, use_fast=False
    )
    pipe = ThreeMLUHiDream.from_pretrained(
        base,
        tokenizer_4=tokenizer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        **components,
    )

    def return_block_output(module, args, output):
        return send_to_device(output, DENOISE_DEVICE)

    for blocks in (
        pipe.transformer.double_stream_blocks,
        pipe.transformer.single_stream_blocks,
    ):
        for block in blocks:
            block.register_forward_hook(return_block_output)
    pipe.transformer = dispatch_model(
        pipe.transformer,
        device_map={
            name: f"mlu:{index}"
            for name, index in config["transformer_device_map"].items()
        },
        main_device=str(DENOISE_DEVICE),
        force_hooks=True,
    )
    pipe.vae, _ = cpu_offload_with_hook(pipe.vae, execution_device=DENOISE_DEVICE)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


def encode_prompt(pipe, prompt, max_sequence_length):
    from accelerate import cpu_offload_with_hook
    from accelerate.hooks import remove_hook_from_module
    from accelerate.utils import send_to_device

    with ExitStack() as cleanup:
        for name in ENCODERS:
            encoder, hook = cpu_offload_with_hook(
                getattr(pipe, name), execution_device=TEXT_DEVICE
            )
            cleanup.callback(remove_hook_from_module, encoder, recurse=True)
            cleanup.callback(hook.offload)

            def offload_encoder(module, args, output, offload=hook.offload):
                offload()

            cleanup.enter_context(encoder.register_forward_hook(offload_encoder))

        embeddings = pipe.encode_prompt(
            prompt=prompt,
            do_classifier_free_guidance=False,
            device=TEXT_DEVICE,
            dtype=torch.bfloat16,
            max_sequence_length=max_sequence_length,
        )
    return send_to_device(embeddings, DENOISE_DEVICE)


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    path = Path(__file__).resolve().parents[3] / "models/hidream_i1_dev/config.json"
    config = json.loads(path.read_text())
    if torch.mlu.device_count() != 3:
        raise RuntimeError("HiDream-I1-Dev requires three visible MLU590 cards")
    set_precision()
    torch.set_num_threads(8)
    pipe = load_pipeline(config)
    sampling = config["sampling"]
    for request in requests:
        t5, _, llama, _, pooled, _ = encode_prompt(
            pipe, request["prompt"], sampling["max_sequence_length"]
        )
        generator = torch.Generator(DENOISE_DEVICE).manual_seed(request["seed"])
        image = pipe(
            prompt_embeds_t5=t5,
            prompt_embeds_llama3=llama,
            pooled_prompt_embeds=pooled,
            generator=generator,
            **sampling,
        ).images[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


if __name__ == "__main__":
    main()
