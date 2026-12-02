# FLUX Midjourney Anime

Generate a single image on an A100.

```sh
bash tianyi/models/flux_midjourney_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_midjourney_anime/bench.png
```

The run applied the LoRA at its default scale of 1.0 to FLUX.1-dev in BF16 with model CPU offload. It generated 512 × 512 images in 20 steps with guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/brushpenbob/flux-midjourney-anime/tree/330ecc166d1383b6a6914c8f62ffcf57c50889e3) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model flux_midjourney_anime
```

The archived results give 80/80 correct single-object prompts and 15/20 correct two-object prompts. The mean of the two category accuracies is **0.875**. [GenEval protocol](../../../evaluation/geneval/README.md)
