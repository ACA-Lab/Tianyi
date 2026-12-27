"""Generate a four-second HY-Motion animation from a text prompt."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from hymotion.network.text_encoders import text_encoder
from hymotion.utils.loaders import load_object
from hymotion.utils.visualize_mesh_web import save_visualization_data


def load_model(device="cuda", *, configure_clip=None):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    repo = Path(snapshot_download(**config["motion"]))
    model = repo / "HY-Motion-1.0"
    text_encoder.LLM_ENCODER_LAYOUT["qwen3"]["module_path"] = snapshot_download(
        **config["qwen"]
    )
    clip = snapshot_download(**config["clip"])
    text_encoder.SENTENCE_EMB_LAYOUT["clipl"]["module_path"] = clip
    settings = yaml.safe_load((model / "config.yml").read_text())
    pipeline = load_object(
        settings["train_pipeline"],
        settings["train_pipeline_args"],
        network_module=settings["network_module"],
        network_module_args=settings["network_module_args"],
    )
    pipeline.load_in_demo(str(model / "latest.ckpt"), build_text_encoder=True)
    if configure_clip:
        configure_clip(pipeline.text_encoder.sentence_emb_text_encoder, Path(clip))
    return pipeline.to(device).eval()


@torch.inference_mode()
def generate(pipeline, prompt, seed, output, name):
    motion = pipeline.generate(
        prompt, [seed], 4.0, cfg_scale=5.0, use_special_game_feat=False
    )
    save_visualization_data(
        output=motion,
        text=prompt,
        rewritten_text=prompt,
        timestamp=name,
        output_dir=str(output),
        output_filename=name,
    )
    return output / f"{name}_000.npz"


def main(*, device="cuda", load_pipeline=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    model = load_model(device) if load_pipeline is None else load_pipeline()
    print(generate(model, args.prompt, args.seed, args.output_dir, "motion"))


if __name__ == "__main__":
    main()
