"""Generate videos from NVIDIA's Wan2.2 A14B FP8 checkpoint on MetaX C500."""

from pathlib import Path

from diffusers.utils import export_to_video
from transformers import T5Tokenizer

from tianyi.models.nvidia_wan22_t2v_a14b_fp8 import infer
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # The checkpoint lists T5TokenizerFast, but the A100 run used SentencePiece.
    checkpoint = config["checkpoint"]
    tokenizer = T5Tokenizer.from_pretrained(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        subfolder="tokenizer",
        local_files_only=True,
    )
    pipe.register_modules(tokenizer=tokenizer)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=export_to_video,
    )
