# FLUX Anime Style Large on MLU590

[Anime Style Large](https://huggingface.co/Nishitbaria/Anime-style-flux-lora-Large/tree/2dead53f7d78e47aae78871a185be7939a18ba42) is a FLUX.1-dev LoRA for anime illustrations. The [A100 configuration](../../../models/flux_anime_style_large/config.json) renders 512 × 512 images in 20 steps with guidance 3.5 and a 256-token limit for T5.

## Inference

The first run downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face. Each component runs in BF16 on MLU590 and moves back to host memory when idle. The MLU generator uses the seed passed on the command line.

```sh
bash tianyi/platforms/MLU_590/flux_anime_style_large/run.sh \
    --prompt 'A cyclist riding past a seaside train station at sunset' \
    --seed 42 --output /outputs/cyclist.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image per prompt with seeds 42–141. The CPU scorer counted 79/80 single-object and 16/20 two-object matches. The mean accuracy was **0.89375** on MLU590 and **0.86875** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_anime_style_large
```
