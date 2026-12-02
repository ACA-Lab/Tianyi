# FLUX Synthetic Anime

Generate a single image on an A100.

```sh
bash tianyi/models/flux_synthetic_anime/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_synthetic_anime/bench.png
```

The archived run loaded a named LoRA at scale 1.0 on FLUX.1-dev in BF16 with model CPU offload. It used 768 × 768 images, 20 steps, guidance scale 3.5 and a CUDA generator. GenEval prompts are used verbatim. [Published adapter](https://huggingface.co/dataautogpt3/FLUX-SyntheticAnime/tree/a304ded4dc9fc5e3bebe3df4e5f87582316b95a4) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model flux_synthetic_anime
```

The archived results give 75/80 correct single-object prompts and 14/20 correct two-object prompts. The mean of the two category accuracies is **0.81875**. The separate 512 × 512 run scored 0.7375. [GenEval protocol](../../../evaluation/geneval/README.md)
