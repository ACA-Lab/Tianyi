"""Generate normalized 272-dimensional HumanML3D motion on MLU590."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from models.llama_model import LLaMAHF, LLaMAHFConfig
from models.tae import Causal_HumanTAE
from sentence_transformers import SentenceTransformer

from tianyi.platforms.MLU_590.motionstreamer.weights import load_weights

ROOT = Path("/opt/tianyi/motionstreamer")
DEVICE = torch.device("mlu:0")


def load_models():
    text_path = snapshot_download(
        "sentence-transformers/sentence-t5-xxl",
        revision="97f38f2f69860f732f602829da6df76ee5c4c0f9",
        allow_patterns=["*.json", "*.safetensors", "spiece.model"],
    )
    text_encoder = SentenceTransformer(text_path, device="cpu", local_files_only=True)
    decoder = (
        Causal_HumanTAE(
            hidden_size=1024,
            down_t=2,
            stride_t=2,
            depth=3,
            dilation_growth_rate=3,
            activation="relu",
            latent_dim=16,
            clip_range=[-30, 20],
        )
        .eval()
        .float()
    )
    transformer = (
        LLaMAHF(LLaMAHFConfig.from_name("Normal_size"), 9, 16, torch.device("cpu"))
        .eval()
        .float()
    )
    for module, path, key in (
        (decoder, "Causal_TAE/net_last.pth", "net"),
        (transformer, "Experiments/t2m_model/latest.pth", "trans"),
    ):
        state = load_weights(path, key)
        module.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        del state
        module.to(DEVICE)
    return text_encoder.eval().to(DEVICE), transformer, decoder


@torch.inference_mode()
def generate(text_encoder, transformer, decoder, end_token, caption, seed):
    torch.manual_seed(seed)
    torch.mlu.manual_seed_all(seed)
    np.random.seed(seed)
    latents = transformer.sample_for_eval_CFG_inference(
        text=caption,
        tokenizer=text_encoder,
        device=DEVICE,
        reference_end_latent=end_token,
        threshold=0.1,
        cfg=4.0,
        temperature=1.0,
        length=312,
        unit_length=4,
    )
    motion = decoder.forward_decoder(latents).squeeze(0).float().cpu().numpy()
    if motion.ndim != 2 or motion.shape[-1] != 272 or not np.isfinite(motion).all():
        raise ValueError(f"Unexpected generated motion shape or values: {motion.shape}")
    return motion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [{"caption": args.prompt, "seed": args.seed, "output": args.output}]
    else:
        parser.error("--prompt requires --output")

    torch.set_num_threads(8)
    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = False
    components = load_models()
    end_token = torch.from_numpy(np.load(ROOT / "reference_end_latent_t2m_272.npy")).to(
        DEVICE
    )
    for request in requests:
        motion = generate(*components, end_token, request["caption"], request["seed"])
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, motion)


if __name__ == "__main__":
    main()
