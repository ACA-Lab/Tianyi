# SceneDreamer landscape evaluation

The three platforms render camera 4 for seeds 42 through 46. Each run
compares its five first frames with the same five [Wikimedia Commons
photographs](references.json) using unbiased polynomial KID from Inception-v3
features. Lower values indicate closer image distributions.

## Inputs

Use the M000698 data preparation step in the Tianyi evaluation kit on
each host. It checks the two input archives and unpacks them under
`outputs/scenedreamer/terrain`. For manual setup, verify the SHA-256
digests of the archives from the M000698 data manifest.

| Archive | SHA-256 |
| --- | --- |
| `maps.tar` | `c605cb432ff78a50cab471ba40d2d41b0d02f73b70916dc01e60998196d89c70` |
| `latents.tar` | `877bfd8fa18d11624594f1b0f32dfff3f620a24d5f5c2c7c1ff9de50cb52f6ef` |

Each seed directory contains `heightmap.npy`, `semanticmap.png`,
`treemap.png` and `latent.npy`. The original terrain generator samples
tree positions and Voronoi sites independently of the render seed.
Sharing the three maps fixes the input landscape.

A100 and C500 draw the style vector in the renderer. MLU590 reads
the corresponding FP32 input because its native generator draws a
different sequence. To regenerate the vectors on A100, use the same
Torch environment as the renderer and run the following from the repository
root after preparing the terrain directories.

```python
from pathlib import Path

import numpy as np
import torch

for seed in range(42, 47):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    style = torch.empty(1, 128, device="cuda", dtype=torch.float32)
    style.normal_(generator=rng)
    dest = Path("outputs/scenedreamer/terrain") / f"seed{seed}" / "latent.npy"
    np.save(dest, style.cpu().numpy(), allow_pickle=False)
```

## Run on the assigned host

### A100

```sh
python3 -m evaluation.scenedreamer_kid.evaluate --terrain-dir outputs/scenedreamer/terrain
```

### Cambricon MLU590

```sh
python3 evaluation/scenedreamer_kid/evaluate_MLU590.py --model scenedreamer \
  --terrain-dir outputs/scenedreamer/terrain --latent-dir outputs/scenedreamer/terrain
```

### MetaX C500

```sh
python3 -m evaluation.scenedreamer_kid.evaluate_MUXIC500 --terrain-dir outputs/scenedreamer/terrain
```

Compare both accelerator results with the same A100 run. The primary
field is `kid` in each run's `metrics.json`.
