"""Generate 272D motion and recovered 22-joint coordinates from text."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from models.llama_model import LLaMAHF, LLaMAHFConfig
from models.tae import Causal_HumanTAE
from sentence_transformers import SentenceTransformer
from visualization.recover_visualize import recover_from_local_position

HERE = Path(__file__).parent
END_LATENT = Path("/opt/tianyi/motionstreamer/src/reference_end_latent_t2m_272.npy")


def load_weights(model, path, key, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)[key]
    model.load_state_dict(
        {name.removeprefix("module."): value for name, value in checkpoint.items()}
    )
    return model.eval().float().to(device)


def load_model(config, device):
    weights = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[
                "Causal_TAE/net_last.pth",
                "Experiments/t2m_model/latest.pth",
            ],
        )
    )
    decoder = Causal_HumanTAE(
        hidden_size=1024,
        down_t=2,
        stride_t=2,
        depth=3,
        dilation_growth_rate=3,
        activation="relu",
        latent_dim=16,
        clip_range=[-30, 20],
    )
    sampler = LLaMAHF(
        LLaMAHFConfig.from_name("Normal_size"), 9, 16, torch.device("cpu")
    )
    decoder = load_weights(decoder, weights / "Causal_TAE/net_last.pth", "net", device)
    sampler = load_weights(
        sampler, weights / "Experiments/t2m_model/latest.pth", "trans", device
    )
    encoder_path = snapshot_download(**config["text_encoder"])
    encoder = SentenceTransformer(encoder_path, device="cpu", local_files_only=True)
    return sampler, decoder, encoder.eval().to(device)


@torch.inference_mode()
def generate(models, prompt, seed, device, end_latent, sampling):
    sampler, decoder, encoder = models
    torch.manual_seed(seed)
    np.random.seed(seed)
    latents = sampler.sample_for_eval_CFG_inference(
        text=prompt,
        tokenizer=encoder,
        device=device,
        reference_end_latent=end_latent,
        **sampling,
    )
    return decoder.forward_decoder(latents).squeeze(0).float().cpu().numpy()


def main(device="cuda", generate_motion=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSON array of id, prompt and seed"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    requests = (
        json.loads(args.requests.read_text())
        if args.requests
        else [{"id": "motion", "prompt": args.prompt, "seed": args.seed}]
    )
    config = json.loads(args.config.read_text())
    stats = Path(
        snapshot_download(
            **config["normalization"],
            repo_type="dataset",
            allow_patterns=["mean_std/Mean.npy", "mean_std/Std.npy"],
        )
    )
    mean = np.load(stats / "mean_std/Mean.npy")
    std = np.load(stats / "mean_std/Std.npy")
    device = torch.device(device)
    models = load_model(config, device)
    end_latent = torch.from_numpy(np.load(END_LATENT)).to(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for request in requests:
        motion = generate_motion(
            models,
            request["prompt"],
            request["seed"],
            device,
            end_latent,
            config["sampling"],
        )
        joints = recover_from_local_position(motion * std + mean, 22)
        np.savez(args.output_dir / f"{request['id']}.npz", motion=motion, joints=joints)


if __name__ == "__main__":
    main()
