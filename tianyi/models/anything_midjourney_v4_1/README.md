# Anything Midjourney v4.1

Generate a single image on an A100.

```sh
bash tianyi/models/anything_midjourney_v4_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/anything_midjourney_v4_1/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Joeythemonster/anything-midjourney-v-4-1/tree/30f10e5ddc00bd24fd939c0aee63f8ebf1be6a41) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model anything_midjourney_v4_1
```

The archived results give 79/80 correct single-object prompts and 6/20 correct two-object prompts. The mean of the two category accuracies is **0.64375**. [GenEval protocol](../../../evaluation/geneval/README.md)
