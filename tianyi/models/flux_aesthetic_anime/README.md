# FLUX Aesthetic Anime LoRA

Apply the Aesthetic Anime LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/dataautogpt3/FLUX-AestheticAnime/tree/ba98f43cf0059dc67ce2b1a7e718458bd74b9513) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_aesthetic_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_aesthetic_anime/bench.png
```

GenEval accepted 77/80 single-object images and 13/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.80625**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_aesthetic_anime
```
