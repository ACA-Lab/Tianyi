"""Load the Kontext Kohya adapters whose final normalization branch is absent."""

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.kontext_dev.model import load_base


def apply_kohya_lora(pipe, lora):
    path = hf_hub_download(
        lora["repo_id"], filename=lora["weight_name"], revision=lora["revision"]
    )
    state = load_file(path, device="cpu")
    final_down = state["lora_unet_final_layer_linear.lora_down.weight"]
    rank, width = final_down.shape
    # The scored loader paired the final projection with a zero adaptive normalization update.
    state["lora_unet_final_layer_adaLN_modulation_1.lora_down.weight"] = (
        final_down.new_zeros((rank, width))
    )
    state["lora_unet_final_layer_adaLN_modulation_1.lora_up.weight"] = (
        final_down.new_zeros((2 * width, rank))
    )
    pipe.load_lora_weights(state)


def load_kohya_pipeline(config, *, prepare_base=None):
    pipe = load_base()
    if prepare_base is not None:
        prepare_base(pipe)
    pipe.enable_model_cpu_offload()
    apply_kohya_lora(pipe, config["lora"])
    return pipe, config["prompt_prefix"]
