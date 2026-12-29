"""Generate a vertex-colored OBJ with the Hunyuan3D-1 standard model."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from infer import Image2Views, Removebg, Views2Mesh, image_to_views
from PIL import Image

UPSTREAM = Path(image_to_views.__file__).resolve().parents[1]


def load_model(device="cuda:0"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(snapshot_download(**config))
    torch.set_num_threads(4)
    remove_background = Removebg()
    generate_views = Image2Views(
        device=device,
        use_lite=False,
        save_memory=False,
        std_pretrain=str(checkpoint / "mvd_std"),
    )
    generate_mesh = Views2Mesh(
        str(UPSTREAM / "svrm/configs/svrm.yaml"),
        str(checkpoint / "svrm/svrm.safetensors"),
        device=device,
        use_lite=False,
        save_memory=False,
    )
    return remove_background, generate_views, generate_mesh


def reconstruct(model, image_path, output, seed=42, steps=50):
    remove_background, generate_views, generate_mesh = model
    output.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        rgba = remove_background(image)
    rgba.save(output / "input_rgba.png")
    (views, condition), _ = generate_views(
        rgba, seed=seed, steps=steps, guidance_scale=2.0
    )
    views.save(output / "views.jpg")
    condition.save(output / "condition.png")
    generate_mesh(
        views,
        condition,
        seed=seed,
        target_face_count=10000,
        save_folder=str(output),
        do_texture_mapping=False,
    )
    return output / "mesh_vertex_colors.obj"


def main(*, device="cuda:0", generate=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    generate(load_model(device), args.image, args.output_dir, args.seed, args.steps)


if __name__ == "__main__":
    main()
