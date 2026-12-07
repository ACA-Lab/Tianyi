# Zero123++ on GSO100

The evaluator downloads the public IBRNet render archive and extracts the original view-zero RGB rendering for each of the first 100 objects in the team's frozen GSO order. Each rendering conditions one six-view grid and also enters the reference distribution. Seeds run from 42 to 141. [GSO render archive](https://github.com/google-research/ibrnet#data) · [Frozen inputs](fixtures.json)

```bash
python3 -m evaluation.gso_zero123plus.evaluate
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node. The same GSO protocol runs inference on C500 and scores the six view distributions on the CPU.

```bash
python3 -m evaluation.gso_zero123plus.evaluate_MUXIC500
```

For each grid position, the evaluator compares 100 generated views against all 100 real conditioning images using Inception V3 pool3 features from PyTorch FID. The primary KID uses 100 subsets of size 50 with a cubic kernel, and FID is reported alongside it. The score averages the six positions equally. These are distribution metrics and do not assess per-object correspondence or camera accuracy. [PyTorch FID](https://github.com/mseitzer/pytorch-fid)
