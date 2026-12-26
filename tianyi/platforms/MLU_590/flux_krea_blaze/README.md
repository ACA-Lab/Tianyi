# FLUX-Krea-BLAZE on MLU590

[MintLab's FLUX-Krea-BLAZE](https://huggingface.co/MintLab/FLUX-Krea-BLAZE) generates a 1920 × 1088 image in eight UniPC steps. The [shared workflow](../../../models/flux_krea_blaze/workflow.json) starts at 960 × 544. After four steps it doubles the image with Lanczos, encodes it again and adds latent noise at strength 0.28. Both stages use guidance 2 and the same seed.

## Inference

The first run downloads BLAZE, CLIP-L and T5-XXL from Hugging Face and the FLUX.1 VAE from ModelScope. The transformer stores weights in FP8 E5M2. The CPU converts them to BF16 for computation on the MLU.

```sh
bash tianyi/platforms/MLU_590/flux_krea_blaze/run.sh \
    --prompt 'A red bicycle beside a canal' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts on MLU590 and scores the images on CPU. The mean of the single-object and two-object accuracies was **0.92500** on MLU590 and **0.91875** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_krea_blaze
```
