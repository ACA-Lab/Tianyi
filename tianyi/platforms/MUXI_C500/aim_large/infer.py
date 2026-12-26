"""Generate ImageNet images with AiM Large on MetaX C500."""

from pathlib import Path

import numpy as np
import torch
from models.stage2 import mixer_seq_simple

from tianyi.models import aim_imagenet
from tianyi.platforms.MUXI_C500._philox import philox_counters
from tianyi.platforms.MUXI_C500.aim_xlarge.infer import AiMGrouped, ConvPrefillMamba


class LargeMamba(ConvPrefillMamba):
    def update(self, state, x, b, c, dt):
        decay = torch.exp(dt * -torch.exp(self.A_log))
        step = b[:, None, :] * dt[:, :, None]
        state.copy_(
            state * decay[:, :, None, None] + step[:, :, None, :] * x[:, :, :, None]
        )
        return (state * c[:, None, None, :]).sum(-1)


def sample_token(probabilities, num_samples):
    # Advance the MACA generator once, then use the same offset for the CUDA exponential race.
    seed, offset = np.frombuffer(torch.cuda.get_rng_state().numpy(), dtype="<u8")
    native_multinomial(probabilities, num_samples)
    words = philox_counters(int(seed), int(offset), probabilities.numel())[0]
    uniform = (words.astype(np.float32) + 0.5) * np.float32(2**-32)
    half_eps = np.float32(np.finfo(np.float32).eps / 2)
    noise = np.where(uniform >= 1 - half_eps, half_eps, -np.log(uniform))
    values = probabilities.detach().cpu().numpy()
    tokens = np.argmax(values / noise.reshape(values.shape), axis=1, keepdims=True)
    return torch.from_numpy(tokens).to(probabilities.device)


native_multinomial = torch.multinomial


class AiMLarge(AiMGrouped):
    def sample_cfg(self, sos_token, **kwargs):
        torch.multinomial = sample_token
        try:
            return super().sample_cfg(sos_token, **kwargs)
        finally:
            torch.multinomial = native_multinomial


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    mixer_seq_simple.Mamba2 = LargeMamba
    aim_imagenet.AiM = AiMLarge
    aim_imagenet.main(Path(aim_imagenet.__file__).parent / "aim_large/config.json")
