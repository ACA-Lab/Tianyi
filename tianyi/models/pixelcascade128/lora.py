"""Merge the ComfyUI adapter into Stable Cascade Stage C and its CLIP encoder."""

from collections import defaultdict

from safetensors import safe_open


def weight_index(state):
    return {
        key[:-7].replace(".", "_"): key
        for key in state
        if key.endswith((".weight", "_weight"))
    }


def targets(keys, stage_index, clip_index):
    groups = sorted(
        key.removesuffix(".lora_down.weight")
        for key in keys
        if key.endswith(".lora_down.weight")
    )
    expected = {
        group + suffix
        for group in groups
        for suffix in (".lora_down.weight", ".lora_up.weight", ".alpha")
    }
    if set(keys) != expected:
        raise ValueError("Incomplete PixelCascade LoRA tensors")

    for group in groups:
        if group.startswith("lora_prior_te_"):
            yield group, "clip", clip_index[group.removeprefix("lora_prior_te_")], None
        else:
            flat = group.removeprefix("lora_prior_unet_")
            if flat.endswith(("_to_q", "_to_k", "_to_v")):
                yield (
                    group,
                    "stage",
                    stage_index[flat[:-5] + "_in_proj"],
                    "qkv".index(flat[-1]),
                )
            elif flat.endswith("_attention_attn_out_proj"):
                yield group, "stage", stage_index[flat], None
            else:
                raise ValueError(f"Unknown Stage C LoRA target: {group}")


def merge_lora(stage, clip, path):
    states = {"stage": stage, "clip": clip}
    updates = defaultdict(list)
    with safe_open(str(path), framework="pt", device="cpu") as lora:
        for group, component, key, part in targets(
            lora.keys(), weight_index(stage), weight_index(clip)
        ):
            updates[component, key].append((group, part))

        for (component, key), patches in updates.items():
            state = states[component]
            weight = state[key]
            merged = weight.float().clone()
            if patches[0][1] is not None and {part for _, part in patches} != {0, 1, 2}:
                raise ValueError(f"Incomplete fused QKV projection: {key}")
            for group, part in patches:
                down = lora.get_tensor(group + ".lora_down.weight").float()
                up = lora.get_tensor(group + ".lora_up.weight").float()
                alpha = lora.get_tensor(group + ".alpha").item()
                delta = (up @ down) * (alpha / down.shape[0])
                target = merged if part is None else merged.chunk(3)[part]
                if target.shape != delta.shape:
                    raise ValueError(f"LoRA shape differs from target: {group}")
                target.add_(delta)
            state[key] = merged.to(weight.dtype)
