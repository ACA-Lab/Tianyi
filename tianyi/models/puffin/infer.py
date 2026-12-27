"""Estimate roll, pitch and field of view from one image with Puffin Base."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from mmengine.config import ConfigDict
from mmengine.model import BaseModel
from PIL import Image
from src.models.puffin.model import Qwen2p5RadioStableDiffusion3HFDynamic, build_mlp
from src.models.radiov3.hf_model import RADIOConfig, RADIOModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


class PuffinUnderstanding(Qwen2p5RadioStableDiffusion3HFDynamic):
    def __init__(self, radio_config, qwen):
        BaseModel.__init__(self)
        self.max_length = 256
        self.fold_size = 2
        self.prompt_template = ConfigDict(
            SYSTEM="<|im_start|>system\n{system}<|im_end|>\n",
            INSTRUCTION="<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n",
            SUFFIX="<|im_end|>",
            IMG_START_TOKEN="<|vision_start|>",
            IMG_END_TOKEN="<|vision_end|>",
            IMG_CONTEXT_TOKEN="<|image_pad|>",
            SUFFIX_AS_EOS=True,
            SEP="\n",
            STOP_WORDS=["<|im_end|>", "<|endoftext|>"],
        )
        self.visual_encoder = RADIOModel(RADIOConfig.from_pretrained(radio_config))
        self.llm = AutoModelForCausalLM.from_config(
            AutoConfig.from_pretrained(qwen),
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(qwen)
        self.projector = build_mlp(
            hidden_size=self.visual_encoder.model.embed_dim * 4,
            projector_dim=self.llm.config.hidden_size,
            z_dim=self.llm.config.hidden_size,
        )
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(
            self.prompt_template.IMG_CONTEXT_TOKEN
        )


def load_pipeline(config, *, device="cuda"):
    radio = Path(hf_hub_download(**config["radio"])).parent
    model = PuffinUnderstanding(radio, snapshot_download(**config["qwen"]))
    checkpoint = torch.load(
        hf_hub_download(**config["checkpoint"]),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(
        {
            key: value
            for key, value in state.items()
            if key.startswith(("visual_encoder.", "llm.", "projector."))
        },
        strict=True,
    )
    model.to(device=device, dtype=torch.bfloat16)
    # The author's train override also accesses generation modules.
    torch.nn.Module.train(model, False)
    return model


@torch.inference_mode()
def estimate(model, path, prompt, max_new_tokens):
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    side = min(width, height)
    x, y = (width - side) // 2, (height - side) // 2
    image = image.crop((x, y, x + side, y + side)).resize((512, 512))
    pixels = torch.from_numpy(np.array(image)).float().div(255).mul(2).sub(1)
    return model.understand(
        prompt=prompt,
        pixel_values=[pixels.permute(2, 0, 1)],
        max_new_tokens=max_new_tokens,
        progress_bar=False,
    )[0]


def main(*, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default=config["prompt"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    images = json.loads(args.requests.read_text()) if args.requests else [args.image]
    model = load_pipeline(config, device=device)
    rows = [
        {
            "id": Path(image).name,
            "output_text": estimate(
                model, image, args.prompt, config["max_new_tokens"]
            ),
        }
        for image in images
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
