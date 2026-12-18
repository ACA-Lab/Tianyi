"""Run LightX2V Wan2.1 CausVid on MetaX C500."""

import torch

from tianyi.models.lightx2v_wan21_causvid import infer as causvid
from tianyi.models.lightx2v_wan21_causvid.infer import wan_sdpa


def grouped_sdpa(q, k, v, **kwargs):
    # From the fourth cached block, five heads at a time fit in C500 memory.
    if k.size(-3) < 18720:
        return wan_sdpa(q, k, v)

    groups = zip(q.split(5, dim=-2), k.split(5, dim=-2), v.split(5, dim=-2))
    return torch.cat([wan_sdpa(*heads) for heads in groups], dim=-1)


# The A100 runner spawns a fresh Python process for each clip.
if __name__ == "__mp_main__":
    causvid.wan_sdpa = grouped_sdpa
elif __name__ == "__main__":
    causvid.main()
