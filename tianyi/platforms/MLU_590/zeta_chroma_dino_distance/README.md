# Zeta-Chroma Base DINO Distance on MLU590

[Zeta-Chroma](https://huggingface.co/lodestones/Zeta-Chroma/tree/3a76053a0a4ce9b53c8c76739cccf91f69af2910) generates a 1024 × 1024 image from a text prompt. The sampler outputs RGB values directly, so the [workflow](../../../models/zeta_chroma_dino_distance/workflow.json) skips VAE decoding.

## Inference

The command uses 50 Euler steps, the simple schedule and guidance 4. It writes the image to `outputs/bench.png`.

```bash
tianyi/platforms/MLU_590/zeta_chroma_dino_distance/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

The [GenEval subset](../../../../evaluation/geneval/README.md) contains 80 single-object prompts and 20 two-object prompts. The final score gives each category equal weight.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model zeta_chroma_dino_distance
```

Both platforms scored 77/80 and 19/20, for a mean of 0.95625. See `outputs/zeta_chroma_dino_distance/geneval100-mlu590/geneval_metrics.json` for the category scores.
