# Nunchaku 0.3.1 FLUX.1-dev on MetaX C500

[Nunchaku](https://huggingface.co/mit-han-lab/svdq-int4-flux.1-dev) compresses
the FLUX.1-dev text-to-image transformer with INT4 weights and low-rank
projections. C500 uses PyTorch for the packed projections and attention.
It shares the [A100 pipeline and settings](../../../models/nunchaku_031_flux1_dev/README.md)
for 768 × 768 images, 28 steps, guidance 3.5 and a 512-token limit.
CLIP, T5 and the VAE run in BF16.

## Inference

Build the [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your card's render node. The first run downloads the
INT4 transformer from Hugging Face and the remaining
[FLUX.1-dev components](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

```sh
bash tianyi/platforms/MUXI_C500/nunchaku_031_flux1_dev/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
use device seeds 42–141. C500 scored 0.8875 and A100 scored 0.9125.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nunchaku_031_flux1_dev
```
