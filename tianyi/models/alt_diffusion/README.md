# AltDiffusion

Generate a single image on an A100.

```sh
bash tianyi/models/alt_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/alt_diffusion/bench.png
```

The archived run used the multilingual Roberta text encoder in FP16. It generated 512 × 512 images in 50 steps with guidance scale 7.5, the PNDMScheduler scheduler and a CPU random generator. [Published model](https://huggingface.co/BAAI/AltDiffusion/tree/42b9d8b2c451594f05f720806af741b37e39ae8d) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model alt_diffusion
```

The archived results give 68/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.55**. [GenEval protocol](../../../evaluation/geneval/README.md)
