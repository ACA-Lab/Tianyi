"""Use PyTorch attention for Qwen Image Edit on C500."""

import importlib.util

find_spec = importlib.util.find_spec


def find_spec_without_flash_attn(name, package=None):
    if name == "flash_attn":
        return None
    return find_spec(name, package)


importlib.util.find_spec = find_spec_without_flash_attn
