"""Prepare the native HunyuanVideo directory from the published components."""

import tempfile
from pathlib import Path

import torch
from filelock import FileLock
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, LlavaForConditionalGeneration


def prepare_checkpoint(config):
    root = Path(torch.hub.get_dir()) / "hunyuan-video"
    root.mkdir(parents=True, exist_ok=True)
    revisions = [config[name]["revision"] for name in ("base", "llava", "clip")]
    checkpoint = root / "_".join(revisions)
    with FileLock(str(checkpoint) + ".lock"):
        if checkpoint.is_dir():
            return checkpoint
        base = Path(snapshot_download(**config["base"]))
        clip = Path(snapshot_download(**config["clip"]))
        llava = snapshot_download(**config["llava"])
        with tempfile.TemporaryDirectory(dir=root) as temp:
            prepared = Path(temp) / "checkpoint"
            prepared.mkdir()
            (prepared / "hunyuan-video-t2v-720p").symlink_to(
                base / "hunyuan-video-t2v-720p"
            )
            (prepared / "text_encoder_2").symlink_to(clip)
            encoder = prepared / "text_encoder"
            model = LlavaForConditionalGeneration.from_pretrained(
                llava, torch_dtype=torch.float16, low_cpu_mem_usage=True
            )
            model.language_model.save_pretrained(encoder)
            AutoProcessor.from_pretrained(llava).tokenizer.save_pretrained(encoder)
            prepared.rename(checkpoint)
    return checkpoint
