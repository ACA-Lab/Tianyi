# Midjourney Graffiti

Generate a single image on an A100.

```sh
bash tianyi/models/midjourney_graffiti/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/midjourney_graffiti/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/ShadoWxShinigamI/midjourney-graffiti/tree/88e4d3cfa8d8a6c55420bdb4bcf226535f99c5ec) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model midjourney_graffiti
```

The archived results give 79/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.64375**. [GenEval protocol](../../../evaluation/geneval/README.md)
