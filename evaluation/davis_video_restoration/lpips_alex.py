"""Evaluate paired DAVIS frames with the CPU LPIPS-AlexNet v0.1 network."""

import lpips
import numpy as np
import torch


def normalize(frame):
    chw = np.ascontiguousarray(frame.transpose(2, 0, 1))
    return torch.from_numpy(chw).float().div_(127.5).sub_(1).unsqueeze(0)


class AlexDistance:
    def __init__(self):
        torch.set_num_threads(4)
        self.model = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().cpu()

    @torch.inference_mode()
    def __call__(self, reference, generated):
        scores = [
            self.model(normalize(output), normalize(target)).item()
            for target, output in zip(reference, generated)
        ]
        return float(np.mean(scores))
