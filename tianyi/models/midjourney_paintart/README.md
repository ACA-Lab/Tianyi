# Midjourney v4 PaintArt

Generate a single image on an A100.

```sh
bash tianyi/models/midjourney_paintart/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/midjourney_paintart/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/ShadoWxShinigamI/Midjourney-v4-PaintArt/tree/a10c891136a5a489d2fb3e5f40a30225940dc0cf) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model midjourney_paintart
```

The archived results give 77/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.68125**. [GenEval protocol](../../../evaluation/geneval/README.md)
