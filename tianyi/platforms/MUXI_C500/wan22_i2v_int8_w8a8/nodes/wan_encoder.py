"""Encode the Wan reference frames on CPU and return BF16 latents to C500."""

import torch
import torch.nn.functional as F
from comfy.ldm.wan.vae import AttentionBlock, WanVAE

NODE_CLASS_MAPPINGS = {}
wan_encode = WanVAE.encode


def attention(q, k, v):
    tokens = [t.flatten(2).transpose(1, 2).unsqueeze(1) for t in (q, k, v)]
    output = F.scaled_dot_product_attention(*tokens)
    return output.squeeze(1).transpose(1, 2).reshape_as(q)


@torch.inference_mode()
def encode(self, x):
    # The decoder stays on C500. Copy only the BF16 encoder weights for CPU math.
    with torch.device("meta"):
        vae = WanVAE(dim=96, z_dim=16, temperal_downsample=[False, True, True])
    del vae.decoder, vae.conv2
    for target, source in ((vae.encoder, self.encoder), (vae.conv1, self.conv1)):
        state = {
            name: value.to(device="cpu", dtype=torch.float32)
            for name, value in source.state_dict().items()
        }
        target.load_state_dict(state, assign=True)
    vae.eval()
    for layer in vae.encoder.modules():
        if isinstance(layer, AttentionBlock):
            layer.optimized_attention = attention

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(8)
        frames = x.to(device="cpu", dtype=torch.float32)
        return wan_encode(vae, frames).to(x)
    finally:
        torch.set_num_threads(threads)


WanVAE.encode = encode
