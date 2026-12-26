"""Reconstruct a low-polygon mesh from points and normals with MeshAnything."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import trimesh
from accelerate.utils import set_seed
from huggingface_hub import hf_hub_download
from main import Dataset
from MeshAnything.models.meshanything import MeshAnything
from safetensors.torch import load_file

REPO_ID = "Yiwen-ntu/MeshAnything"
REVISION = "d023238e47212c8800380ef008f4f7822824a705"
BERT_LAYERS = "tokenizer.decoder.layer."
BERT_NAMES = {
    "out_proj_weight": "attention.output.dense.weight",
    "out_proj_bias": "attention.output.dense.bias",
    "linear1_weight": "intermediate.dense.weight",
    "linear1_bias": "intermediate.dense.bias",
    "linear2_weight": "output.dense.weight",
    "linear2_bias": "output.dense.bias",
    "norm1_weight": "attention.output.LayerNorm.weight",
    "norm1_bias": "attention.output.LayerNorm.bias",
    "norm2_weight": "output.LayerNorm.weight",
    "norm2_bias": "output.LayerNorm.bias",
}


def native_bert_state(checkpoint):
    state = {}
    for key, tensor in checkpoint.items():
        if key.startswith(BERT_LAYERS):
            layer, name = key[len(BERT_LAYERS) :].split(".", 1)
            prefix = f"{BERT_LAYERS}{layer}."
            if name in ("in_proj_weight", "in_proj_bias"):
                param = name.removeprefix("in_proj_")
                for projection, value in zip(
                    ("query", "key", "value"), tensor.chunk(3)
                ):
                    state[f"{prefix}attention.self.{projection}.{param}"] = value
                continue
            key = prefix + BERT_NAMES.get(name, name)
        state[key] = tensor
    return state


def load_pipeline(device="cuda:0"):
    opt = hf_hub_download(
        "facebook/opt-350m",
        "config.json",
        revision="08ab08cc4b72ff5593870b5d527cf4230323703c",
    )
    bert = hf_hub_download(
        "google-bert/bert-base-uncased",
        "config.json",
        revision="86b5e0934494bd15c9632b12f734a8a67f723594",
    )
    checkpoint = hf_hub_download(REPO_ID, "MeshAnything_350m.pth", revision=REVISION)
    model = MeshAnything(
        SimpleNamespace(
            llm=opt,
            bert_config=bert,
            n_max_triangles=800,
            codebook_size=8192,
            codebook_dim=1024,
        )
    )
    # The released BERT encoder has fused QKV tensors from BetterTransformer.
    model.load_state_dict(
        native_bert_state(
            load_file(checkpoint, device="cpu" if device.startswith("mlu") else device)
        )
    )
    return model.to(device).eval()


def generate(model, input_path, seed):
    set_seed(seed)
    dataset = Dataset("pc_normal", [str(input_path)], seed=seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1)
    device = next(model.parameters()).device
    points = next(iter(loader))["pc_normal"].to(device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16):
        triangles = model(points, sampling=False)[0]
    vertices = triangles[~torch.isnan(triangles[:, 0, 0])].reshape(-1, 3).cpu()
    faces = torch.arange(len(vertices)).reshape(-1, 3).numpy()
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())
    mesh.fix_normals()
    return mesh


def main(load_model=load_pipeline):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="NumPy array of XYZ and normals"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mesh = generate(load_model(), args.input, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output)


if __name__ == "__main__":
    main()
