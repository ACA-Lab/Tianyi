"""Reconstruct a mesh with the TripoSF VAE on MetaX C500."""

import inference as triposf
import torch
from safetensors.torch import load_file
from triposf.modules.sparse.conv.conv_torchsparse import SparseConv3d

from tianyi.models.triposf import infer as reference


class TripoSFVAE(triposf.TripoSFVAEInference):
    def load_weights(self):
        state = load_file(self.cfg.weight)
        for name, module in self.named_modules():
            if isinstance(module, SparseConv3d):
                weight = state.pop(f"{name}.conv.weight")
                # Convert spconv's [out, z, y, x, in] layout to TorchSparse.
                state[f"{name}.conv.kernel"] = (
                    weight.permute(3, 2, 1, 4, 0)
                    .contiguous()
                    .reshape_as(module.conv.kernel)
                )
        self.load_state_dict(state)


def load_model():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return reference.load_model(TripoSFVAE)


if __name__ == "__main__":
    reference.main(load_model)
