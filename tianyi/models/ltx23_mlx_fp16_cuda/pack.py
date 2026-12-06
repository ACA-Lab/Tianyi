"""Pack the pinned MLX tensors for ComfyUI without changing their values."""

from fcntl import LOCK_EX, flock
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

REPO = "gajesh/LTX-2.3-mlx-fp16"
REVISION = "b58b3365a071cde418b8428b64eef442152767ff"
TOKENIZER = "text_encoder/tokenizer.model"

COMPONENTS = {
    "transformer.safetensors": (
        [("transformer/model-*.safetensors", "model.diffusion_model.")],
        4444,
    ),
    "gemma3_text.safetensors": ([("text_encoder/model-*.safetensors", "model.")], 627),
    "text_embedding_projection.safetensors": (
        [("text_embedding_projection/model.safetensors", "text_embedding_projection.")],
        4,
    ),
    "video_vae.safetensors": (
        [
            ("vae_decoder/model.safetensors", "decoder."),
            ("vae_stats/model.safetensors", "per_channel_statistics."),
        ],
        86,
    ),
    "audio_vae.safetensors": (
        [
            ("audio_vae/model.safetensors", "audio_vae."),
            ("vocoder/model.safetensors", "vocoder."),
        ],
        1329,
    ),
    "spatial_upsampler_x2.safetensors": ([("upsampler/model.safetensors", "")], 72),
}
MODEL_CONFIG_COMPONENTS = {
    "transformer.safetensors",
    "video_vae.safetensors",
    "audio_vae.safetensors",
}


def transformer_key(key):
    for source, target in (
        (".to_out.", ".to_out.0."),
        (".ff.proj_in.", ".ff.net.0.proj."),
        (".ff.proj_out.", ".ff.net.2."),
        (".audio_ff.proj_in.", ".audio_ff.net.0.proj."),
        (".audio_ff.proj_out.", ".audio_ff.net.2."),
    ):
        key = key.replace(source, target)
    return key


def pack_component(filename, source, output):
    inputs, expected_count = COMPONENTS[filename]
    tensors = {}
    for pattern, prefix in inputs:
        for shard in sorted(source.glob(pattern)):
            with safe_open(str(shard), framework="pt", device="cpu") as weights:
                for key in weights.keys():
                    name = (
                        transformer_key(key)
                        if filename == "transformer.safetensors"
                        else key
                    )
                    tensors[prefix + name] = weights.get_tensor(key)

    if filename == "gemma3_text.safetensors":
        # ComfyUI's Gemma text encoder reads the SentencePiece model from the checkpoint.
        tensors["spiece_model"] = torch.frombuffer(
            bytearray((source / TOKENIZER).read_bytes()), dtype=torch.uint8
        )
    if len(tensors) != expected_count:
        raise ValueError(
            f"{filename} has {len(tensors)} tensors, expected {expected_count}"
        )

    metadata = {"format": "pt"}
    if filename in MODEL_CONFIG_COMPONENTS:
        metadata["config"] = (source / "config.json").read_text()
    elif filename == "spatial_upsampler_x2.safetensors":
        metadata["config"] = Path(__file__).with_name("upsampler.json").read_text()
    save_file(tensors, str(output), metadata=metadata)


def resolve_component(spec):
    filename = spec["filename"]
    cache = Path(torch.hub.get_dir()) / "ltx23_mlx_fp16_comfy" / REVISION
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / filename
    with (cache / f"{filename}.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if target.is_file():
            return target

        patterns = [pattern for pattern, _ in COMPONENTS[filename][0]]
        if filename in MODEL_CONFIG_COMPONENTS:
            patterns.append("config.json")
        if filename == "gemma3_text.safetensors":
            patterns.append(TOKENIZER)
        source = Path(
            snapshot_download(REPO, revision=REVISION, allow_patterns=patterns)
        )
        with TemporaryDirectory(prefix="pack-", dir=cache) as directory:
            staged = Path(directory) / filename
            pack_component(filename, source, staged)
            staged.replace(target)
    return target
