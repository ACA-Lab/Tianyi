# FLUX Anime Style Large LoRA

Apply the Anime Style Large LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/Nishitbaria/Anime-style-flux-lora-Large/tree/2dead53f7d78e47aae78871a185be7939a18ba42) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_anime_style_large/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_anime_style_large/bench.png
```

GenEval accepted 79/80 single-object images and 15/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.86875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_anime_style_large
```
