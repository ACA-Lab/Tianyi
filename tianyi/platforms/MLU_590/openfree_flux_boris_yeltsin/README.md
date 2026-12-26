# FLUX Boris Yeltsin on MLU590

This portrait LoRA runs on FLUX.1-dev in BF16 at its default scale of 1.0.
The MLU adapter computes the rotary position embeddings on the CPU to preserve
the FP64 frequencies used by Diffusers 0.36.0. The transformer runs on the MLU.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from
ModelScope and the [portrait LoRA](https://huggingface.co/openfree/boris-yeltsin/tree/3e00908e070bb9ef97b811e9c72c5a4d69dcf540)
from Hugging Face. The [A100 configuration](../../../models/openfree_flux_boris_yeltsin/config.json)
uses 512 × 512, 20 Euler steps, guidance 3.5 and a 256-token limit.
Philox approximates the initial CUDA noise from the same seed.

```bash
bash tianyi/platforms/MLU_590/openfree_flux_boris_yeltsin/run.sh \
    --prompt 'a studio portrait of Boris Yeltsin' --seed 42 --output /outputs/openfree_flux_boris_yeltsin/portrait.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_boris_yeltsin
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141. The CPU
scorer averages the accuracies of the 80 single-object and 20 two-object prompts.
MLU590 scored **0.80000** and A100 **0.78750**.
