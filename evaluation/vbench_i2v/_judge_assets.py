"""Bind VBench's local asset layout to the public snapshot of the frozen judges."""

import os
from contextlib import contextmanager
from functools import partial
from pathlib import Path

REPO = "dc-ai/vbench_pretrained_models"
REVISION = "d6ddad44430e861088ae49409dac073d04dc7e12"
VBENCH_FILES = (
    "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth",
    "amt_model/amt-s.pth",
    "clip_model/ViT-B-32.pt",
    "clip_model/ViT-L-14.pt",
    "dino_model/dino_vitbase16_pretrain.pth",
    "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
    "raft_model/models/raft-things.pth",
)
DREAMSIM_FILES = (
    "clip_vitb16_pretrain.pth.tar",
    "dino_vitb16_pretrain.pth",
    "open_clip_vitb16_pretrain.pth.tar",
    "ensemble_lora/adapter_config.json",
    "ensemble_lora/adapter_model.safetensors",
)


def link(target, location):
    location.parent.mkdir(parents=True, exist_ok=True)
    if not location.is_symlink():
        location.symlink_to(target)


@contextmanager
def prepare_judges(work):
    import torch
    from huggingface_hub import snapshot_download

    tracker = "torch_hub/checkpoints/cotracker2.pth"
    files = [*VBENCH_FILES, tracker, *("dreamsim_model/" + n for n in DREAMSIM_FILES)]
    snapshot = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=files))
    cache = work / "judge_cache"
    os.environ["VBENCH_CACHE_DIR"] = str(cache)
    for filename in VBENCH_FILES:
        link(snapshot / filename, cache / filename)
    link(Path("/opt/dino"), cache / "dino_model/facebookresearch_dino_main")
    link(snapshot / "dreamsim_model", work / "models")
    checkpoints = cache / "checkpoints"
    link(snapshot / tracker, checkpoints / "cotracker2.pth")
    link(
        snapshot / "dino_model/dino_vitbase16_pretrain.pth",
        checkpoints / "dino_vitbase16_pretrain.pth",
    )

    # DreamSim resets the Torch Hub directory. Keep both upstream hubconf loaders
    # on the two archived repositories and the same checkpoint bytes across judges.
    original_load = torch.hub.load
    original_state = torch.hub.load_state_dict_from_url
    sources = {
        "facebookresearch/dino:main": "/opt/dino",
        "facebookresearch/co-tracker": "/opt/cotracker",
    }

    def load(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir in sources:
            repo_or_dir = sources[repo_or_dir]
            kwargs["source"] = "local"
        return original_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = load
    torch.hub.load_state_dict_from_url = partial(
        original_state, model_dir=str(checkpoints)
    )
    try:
        yield
    finally:
        torch.hub.load = original_load
        torch.hub.load_state_dict_from_url = original_state
