"""Generate MeshCoder's Blender geometry instructions from a point cloud."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from llama_recipes.custom_models.modeling_llama_3_2 import LlamaForCausalLM
from llama_recipes.custom_models.modules.shape_tokenizer import ShapeTokenizer
from llama_recipes.datasets.npz_dataset import GeneralNpzDataset
from peft import PeftModel
from transformers import AutoTokenizer

POINT_COUNT = 16_384


def load_pipeline(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[
                "Llama3.2-1B/*",
                "adapter_config.json",
                "adapter_model.safetensors",
                "config.yaml",
                "shape_tokenizer.pt",
            ],
        )
    )
    base = checkpoint / "Llama3.2-1B"
    model = LlamaForCausalLM.from_pretrained(
        base, local_files_only=True, low_cpu_mem_usage=True, torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(model, checkpoint, local_files_only=True)
    shape_tokenizer = ShapeTokenizer(
        **yaml.safe_load((checkpoint / "config.yaml").read_text())
    )
    weights = torch.load(
        checkpoint / "shape_tokenizer.pt", map_location="cpu", weights_only=False
    )
    shape_tokenizer.load_state_dict(weights["model_state_dict"])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model.eval().to(device), shape_tokenizer.eval().to(device), tokenizer


@torch.inference_mode()
def generate(points_file, seed=910, *, device="cuda"):
    torch.manual_seed(seed)
    torch.get_device_module(device).manual_seed(seed)
    model, shape_tokenizer, tokenizer = load_pipeline(device)
    points = np.asarray(
        GeneralNpzDataset(str(points_file), rank=0, world_size=1)[0]["points"]
    )
    if points.shape[0] != POINT_COUNT:
        raise ValueError(f"Expected {POINT_COUNT} input points")
    xyz = points[:, :3]
    point_input = np.concatenate((xyz, np.zeros_like(xyz)), axis=1)
    shape = shape_tokenizer(
        torch.from_numpy(point_input).float().to(device)[None], mask=None
    )

    prefix = tokenizer.encode(
        tokenizer.bos_token
        + "Write Blender Python script according to the following instructions:\n",
        add_special_tokens=False,
    )
    suffix = tokenizer.encode("\n---\nCode:\n", add_special_tokens=False)
    prompt = model(
        input_ids=torch.tensor([prefix], device=device), only_return_inputs_embeds=True
    )
    response = model(
        input_ids=torch.tensor([suffix], device=device), only_return_inputs_embeds=True
    )
    output = model.generate(
        inputs_embeds=torch.cat((prompt, shape, response), dim=1),
        max_new_tokens=5000,
        do_sample=False,
        use_cache=True,
    )
    return tokenizer.batch_decode(output, skip_special_tokens=True)[0]


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=910)
    args = parser.parse_args()
    code = generate(args.points, args.seed, device=device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(code)


if __name__ == "__main__":
    main()
