"""Load the original TRELLIS text pipeline and export a mesh."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import trimesh
from huggingface_hub import snapshot_download
from trellis.pipelines import TrellisTextTo3DPipeline

DECODER = "JeffreyXiang/TRELLIS-image-large"
DECODER_REVISION = "25e0d31ffbebe4b5a97464dd851910efc3002d96"
CLIP = "diffusers/FLUX.1-dev-bnb-4bit"
CLIP_REVISION = "27114c0933fb58aea21f707e113c25e8c6558487"
CLIP_FILES = [
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
]


def load_pipeline(checkpoint, *, device="cuda"):
    torch.set_num_threads(4)
    model = Path(
        snapshot_download(**checkpoint, allow_patterns=["pipeline.json", "ckpts/*"])
    )
    config = json.loads((model / "pipeline.json").read_text())
    settings = config["args"]
    decoder_files = [
        f"{path.removeprefix(DECODER + '/')}.{extension}"
        for path in settings["models"].values()
        if path.startswith(DECODER + "/")
        for extension in ("json", "safetensors")
    ]
    decoder = Path(
        snapshot_download(
            DECODER, revision=DECODER_REVISION, allow_patterns=decoder_files
        )
    )
    clip = Path(
        snapshot_download(CLIP, revision=CLIP_REVISION, allow_patterns=CLIP_FILES)
    )
    with TemporaryDirectory() as directory:
        stage = Path(directory)
        for key, path in settings["models"].items():
            if path.startswith(DECODER + "/"):
                asset = decoder / path.removeprefix(DECODER + "/")
            else:
                asset = model / path
            settings["models"][key] = os.path.relpath(asset, stage)
        clip_stage = stage / "clip"
        clip_stage.mkdir()
        for name in CLIP_FILES:
            (clip_stage / Path(name).name).symlink_to(clip / name)
        settings["text_cond_model"] = str(clip_stage)
        (stage / "pipeline.json").write_text(json.dumps(config))
        pipe = TrellisTextTo3DPipeline.from_pretrained(str(stage))
    pipe.to(torch.device(device))
    return pipe


@torch.inference_mode()
def generate(pipe, condition, seed, output, steps=None):
    sampler = {} if steps is None else {"steps": steps}
    mesh = pipe.run(
        condition,
        seed=seed,
        num_samples=1,
        formats=["mesh"],
        sparse_structure_sampler_params=sampler,
        slat_sampler_params=sampler,
    )["mesh"][0]
    output.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(
        vertices=mesh.vertices.cpu().numpy(),
        faces=mesh.faces.cpu().numpy(),
        process=False,
    ).export(output)


def main(config, *, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pipe = load_pipeline(json.loads(config.read_text()), device=device)
    generate(pipe, args.prompt, args.seed, args.output, args.steps)
