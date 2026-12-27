"""Load WaLa without CUDA graph compilation or sparse convolutions."""

import json
from pathlib import Path

import pywt
import torch


class SparseComposer(torch.nn.Module):
    """Dense mesh export only reads the wavelet coefficient shapes."""

    def __init__(self, input_shape, J, wave, mode, inverse_dwt_module=None):
        super().__init__()
        self.shape_list = [input_shape]
        length = pywt.Wavelet(wave).dec_len
        for _ in range(J):
            shape = [pywt.dwt_coeff_len(n, length, mode) for n in self.shape_list[-1]]
            self.shape_list.append(shape)


def load_model(json_path, checkpoint_path):
    from src.latent_module import Trainer_Condition_Network
    from src.model_utils import DotDict

    args = json.loads(Path(json_path).read_text(), object_hook=DotDict)
    args.use_compile = False
    model = Trainer_Condition_Network(args)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", mmap=True, weights_only=True
    )
    state = {
        name.replace("._orig_mod.", "."): value
        for name, value in checkpoint["state_dict"].items()
    }
    missing, extra = model.load_state_dict(state, strict=False)
    unexpected = [key for key in extra if "dwt_sparse_composer" not in key]
    if missing or unexpected:
        raise RuntimeError(f"WaLa checkpoint mismatch: {missing=}, {unexpected=}")
    return model.eval().to("npu")
