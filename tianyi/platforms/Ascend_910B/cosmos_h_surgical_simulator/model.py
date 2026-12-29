"""Single-device inference layers for the Open-H 2B checkpoint."""

import torch
from cosmos_predict2._src.predict2.action.networks.action_conditioned_minimal_v1_lvg_dit import (
    ActionChunkConditionedMinimalV1LVGDiT,
)
from cosmos_predict2._src.predict2.tokenizers.wan2pt1 import WanVAE_
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


def load_dit(checkpoint, device):
    with torch.device("meta"):
        model = ActionChunkConditionedMinimalV1LVGDiT(
            max_img_h=240,
            max_img_w=240,
            max_frames=128,
            in_channels=16,
            out_channels=16,
            patch_spatial=2,
            patch_temporal=1,
            model_channels=2048,
            num_heads=16,
            num_blocks=28,
            concat_padding_mask=True,
            pos_emb_cls="rope3d",
            pos_emb_learnable=True,
            pos_emb_interpolation="crop",
            use_adaln_lora=True,
            adaln_lora_dim=256,
            atten_backend="torch",
            extra_per_block_abs_pos_emb=False,
            rope_h_extrapolation_ratio=3.0,
            rope_w_extrapolation_ratio=3.0,
            rope_t_extrapolation_ratio=1.0,
            rope_enable_fps_modulation=False,
            action_dim=44,
            num_action_per_chunk=12,
            timestep_scale=0.001,
            use_crossattn_projection=True,
            crossattn_proj_in_channels=100352,
            crossattn_emb_channels=1024,
            use_wan_fp32_strategy=True,
        )

    state = {
        key.removeprefix("net."): value
        for key, value in load_file(checkpoint).items()
        if key.startswith("net.")
        and not key.startswith("net.accum_")
        and not key.endswith("._extra_state")
    }
    model.load_state_dict(state, assign=True)
    model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)

    # Match Wan's FP32 time embeddings, modulation and output without CUDA autocast.
    model.t_embedder.float()
    model.t_embedding_norm.float()
    model.final_layer.float()
    for block in model.blocks:
        block.adaln_modulation_self_attn.float()
        block.adaln_modulation_cross_attn.float()
        block.adaln_modulation_mlp.float()
    return model


class VideoTokenizer:
    def __init__(self, device):
        checkpoint = hf_hub_download(
            "nvidia/Cosmos-Predict2.5-2B",
            "tokenizer.pth",
            revision="f176dc95b4a70f53ce01c4b302851595e7322b00",
        )
        with torch.device("meta"):
            self.model = WanVAE_(
                dim=96,
                z_dim=16,
                temperal_downsample=[False, True, True],
                temporal_window=16,
            )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, assign=True)
        self.model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)

        # Channel statistics from the Wan2.1 tokenizer.
        mean = [
            -0.7571,
            -0.7089,
            -0.9113,
            0.1075,
            -0.1745,
            0.9653,
            -0.1517,
            1.5508,
            0.4134,
            -0.0715,
            0.5517,
            -0.3632,
            -0.1922,
            -0.9497,
            0.2503,
            -0.2921,
        ]
        std = [
            2.8184,
            1.4541,
            2.3275,
            2.6558,
            1.2196,
            1.7708,
            2.6052,
            2.0743,
            3.2687,
            2.1526,
            2.8652,
            1.5579,
            1.6382,
            1.1253,
            2.8251,
            1.9160,
        ]
        self.scale = [
            torch.tensor(mean, device=device, dtype=torch.bfloat16),
            1.0 / torch.tensor(std, device=device, dtype=torch.bfloat16),
        ]

    def encode(self, video):
        return self.model.encode(video.bfloat16(), self.scale).to(video.dtype)

    def decode(self, latents):
        return self.model.decode(latents.bfloat16(), self.scale).to(latents.dtype)
