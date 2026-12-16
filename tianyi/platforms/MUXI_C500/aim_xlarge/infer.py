"""Generate ImageNet images with AiM XL on MetaX C500."""

import json
from pathlib import Path

import torch
from models.stage2 import mixer_seq_simple
from models.stage2.config_mamba import MambaConfig
from safetensors.torch import load_file
from torch.nn import functional as F

from tianyi.models import aim_imagenet
from tianyi.platforms.MUXI_C500.aim_base.infer import AiMC500
from tianyi.platforms.MUXI_C500.aim_base.mamba import Mamba2


class ConvPrefillMamba(Mamba2):
    """Run the class token through Conv1d and keep the raw inputs for decoding."""

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None):
        conv, state = super().allocate_inference_cache(batch_size, max_seqlen, dtype)
        return conv.contiguous(), state

    def forward(self, hidden, inference_params):
        conv, state = inference_params.key_value_memory_dict[self.layer_idx]
        gate, inputs, dt = self.in_proj(hidden).split(
            [self.inner, self.channels, self.heads], -1
        )
        if inference_params.seqlen_offset == 0:
            channels = inputs.transpose(1, 2)
            conv.copy_(F.pad(channels, (3, 0)))
            state.zero_()
            features = self.conv1d(channels)[:, :, 0]
        else:
            features = self.convolve(inputs[:, 0], conv)
        x, b, c = F.silu(features).split([self.inner, 128, 128], -1)
        x = x.reshape(-1, self.heads, 64)
        y = self.update(state, x, b, c, F.softplus(dt + self.dt_bias)[:, 0])
        y = (y + self.D[:, None] * x).reshape(-1, 1, self.inner)
        return self.out_proj(self.norm(y * F.silu(gate)))


class AiMGrouped(AiMC500):
    @classmethod
    def from_pretrained(cls, directory):
        directory = Path(directory)
        config = MambaConfig(**json.loads((directory / "config.json").read_text()))
        config.fused_add_norm = False
        model = cls(config)
        weights = load_file(directory / "model.safetensors")
        weights["mamba.lm_head.weight"] = weights[
            "mamba.backbone.embeddings.word_embeddings.weight"
        ]
        model.load_state_dict(weights)
        return model


class AiMXL(AiMGrouped):
    def decode_to_img(self, index, z_shape):
        # Sampling uses the default cuDNN TF32 setting. Disable it only during decoding.
        torch.backends.cudnn.allow_tf32 = False
        try:
            return super().decode_to_img(index, z_shape)
        finally:
            torch.backends.cudnn.allow_tf32 = True


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    mixer_seq_simple.Mamba2 = ConvPrefillMamba
    aim_imagenet.AiM = AiMXL
    aim_imagenet.main(Path(aim_imagenet.__file__).parent / "aim_xlarge/config.json")
