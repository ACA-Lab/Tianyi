"""Restore rendered images with Fixer's one-step Cosmos model on Ascend 910B."""

from pathlib import Path

import torch
from cosmos_predict2.models.text2image_dit import DataType, MiniTrainDIT
from cosmos_predict2.module.denoiser_scaling import RectifiedFlowScaling
from cosmos_predict2.tokenizers.tokenizer import CosmosImageTokenizer
from huggingface_hub import snapshot_download
from torch import nn

from tianyi.models.fixer import infer
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_dit(path):
    with torch.device("meta"):
        dit = MiniTrainDIT(
            max_img_h=240,
            max_img_w=240,
            max_frames=128,
            in_channels=16,
            out_channels=16,
            patch_spatial=2,
            patch_temporal=1,
            model_channels=1280,
            num_blocks=20,
            num_heads=20,
            pos_emb_cls="rope3d",
            pos_emb_learnable=True,
            use_adaln_lora=True,
            rope_h_extrapolation_ratio=4.0,
            rope_w_extrapolation_ratio=4.0,
            rope_enable_fps_modulation=False,
        )
    base = torch.load(path, map_location="cpu", weights_only=True)
    # Transformer Engine stores its execution metadata alongside the weights.
    tensors = {
        key.removeprefix("net."): value
        for key, value in base.items()
        if not key.endswith("._extra_state")
    }
    dit.load_state_dict(tensors, assign=True)
    return dit.bfloat16()


class Fixer(nn.Module):
    def __init__(self, root, timestep):
        super().__init__()
        self.tokenizer = CosmosImageTokenizer(
            str(root / "base/tokenizer_fast.pth"), name="tokenizer"
        )
        self.dit = load_dit(root / "base/model_fast_tokenizer.pt")
        state = torch.load(
            root / "pretrained/pretrained_fixer.pkl",
            map_location="cpu",
            weights_only=True,
        )
        self.load_state_dict(state["state_dict_unet"])
        self.tokenizer.load_state_dict(state["state_dict_vae"])
        self.tokenizer.bfloat16()
        self.scaling = RectifiedFlowScaling(1.0, 1.0, True)
        self.register_buffer("timestep", torch.tensor([timestep]))

    def forward(self, image):
        latent = self.tokenizer.encode(image.unsqueeze(2))
        sigma = (self.timestep.to(latent.dtype) / 1000).view(1, 1, 1, 1, 1)
        skip, out, scale, time = self.scaling(sigma)
        # Fixer's unconditional image batch uses a fixed 544 × 960 padding mask.
        prediction = self.dit(
            x_B_C_T_H_W=(latent * scale).to(torch.bfloat16),
            timesteps_B_T=time.reshape(1, 1).to(torch.bfloat16),
            crossattn_emb=torch.zeros(1, 512, 1024, device=image.device),
            fps=torch.full((1,), 24.0, device=image.device),
            padding_mask=torch.zeros(1, 1, 544, 960, device=image.device),
            data_type=DataType.IMAGE,
        )
        return self.tokenizer.decode(skip * latent + out * prediction.float())[:, :, 0]


def load_pipeline(config):
    root = Path(snapshot_download(**config["checkpoint"]))
    model = Fixer(root, config["sampling"]["timestep"])
    return model.eval().requires_grad_(False).to("npu:0")


def restore(model, request, sampling):
    torch.manual_seed(request["seed"])
    infer.restore_image(model, request, sampling, device=torch.device("npu:0"))


if __name__ == "__main__":
    use_fp32()
    run_cli(
        load_pipeline,
        restore,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
