# Flax DALL·E Mini on MLU590

The original DALL·E Mini uses BART to sample 256 image tokens and VQGAN
to decode them into a 256 × 256 image. Both networks run on one MLU590.
BART keeps position embeddings and layer normalization in FP32. The CPU
runs the same JAX top-50 sampler as the Flax model.

## Inference

From the repository root, run the command below. The first run fetches
[BART](https://huggingface.co/flax-community/dalle-mini/tree/dd70b87b3a1cd945142036e7b9a50093796e7299)
and [VQGAN](https://huggingface.co/flax-community/vqgan_f16_16384/tree/38503412bfd13702a4a96b986366a86a62eb322d)
from Hugging Face using the [A100 configuration](../../../models/flax_dalle_mini/config.json).

```bash
bash tianyi/platforms/MLU_590/flax_dalle_mini/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/flax_dalle_mini/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flax_dalle_mini
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The CPU scorer counted 26/80 single-object and 1/20
two-object matches on MLU590. Mean accuracy was **0.18750** on MLU590
and **0.19375** on A100.
