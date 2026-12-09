# FLUX Anime Style Large on MetaX C500

This LoRA gives FLUX.1-dev an anime illustration style. The shared A100 and C500 runner uses BF16 with CPU offload, 512 × 512 images, 20 steps, guidance 3.5 and a sequence limit of 256. Each run seeds the generator on the selected card. [Anime Style Large weights](https://huggingface.co/Nishitbaria/Anime-style-flux-lora-Large/tree/2dead53f7d78e47aae78871a185be7939a18ba42) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`.

```sh
tianyi/platforms/MUXI_C500/flux_anime_style_large/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/README.md) evaluates the same 100 prompts and seeds as A100 using single-object and two-object scores.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_anime_style_large
```
