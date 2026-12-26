from unittest.mock import patch

import numpy as np
import torch

from tianyi.platforms.Ascend_910B.comfy_kontext import main
from tianyi.platforms.Ascend_910B.noise import philox_words


def rounding_bytes(seed, shape):
    # A100 writes the low byte of each Philox word in four thread-sized blocks.
    count = shape.numel()
    threads = min((count + 255) // 256 * 256, 108 * 2048)
    columns = np.arange(threads, dtype=np.uint64)
    result = np.empty(count, dtype=np.uint8)
    for counter, start in enumerate(range(0, count, 4 * threads)):
        words = philox_words(seed, columns, counter)
        block = result[start : start + 4 * threads]
        block[:] = np.concatenate(words)[: block.size]
    return torch.from_numpy(result.reshape(shape))


def load(graph):
    import comfy.lora
    import comfy.model_management
    import comfy.sd
    import comfy.utils
    import comfy_kitchen
    import folder_paths
    import nodes

    def inputs(key):
        return {
            k: v for k, v in graph[key]["inputs"].items() if not isinstance(v, list)
        }

    fp8 = torch.float8_e4m3fn
    path = folder_paths.get_full_path_or_raise(
        "diffusion_models", inputs("183")["unet_name"]
    )
    state, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    for key, tensor in state.items():
        state[key] = tensor.to(fp8).bfloat16()
    with patch.object(
        comfy.model_management,
        "unet_initial_load_device",
        return_value=torch.device("cpu"),
    ):
        model = comfy.sd.load_diffusion_model_state_dict(
            state, model_options={"dtype": torch.bfloat16}, metadata=metadata
        )
    del state
    patched = nodes.LoraLoaderModelOnly().load_lora_model_only(model, **inputs("186"))[
        0
    ]
    for key, patches in patched.patches.items():
        base = comfy.utils.get_attr(model.model, key)
        merged = comfy.lora.calculate_weight(patches, base.half(), key)
        random = rounding_bytes(comfy.utils.string_to_seed(key), merged.shape)
        packed = comfy_kitchen.stochastic_rounding_fp8(merged, random, fp8)
        comfy.utils.set_attr_param(model.model, key, packed.bfloat16())

    def encoder(field):
        path = folder_paths.get_full_path_or_raise(
            "text_encoders", inputs("184")[field]
        )
        return comfy.utils.load_torch_file(path)

    t5 = encoder("clip_name2")
    for key, tensor in t5.items():
        t5[key] = tensor.bfloat16()
    clip = comfy.sd.load_text_encoder_state_dicts(
        [encoder("clip_name1"), t5], clip_type=comfy.sd.CLIPType.FLUX
    )
    return {
        "186": (model,),
        "184": (clip,),
        "39": nodes.VAELoader().load_vae(**inputs("39")),
    }


if __name__ == "__main__":
    main("fluffy_kontext_lora", load, image="133", prompt="181", seed="178", save="180")
