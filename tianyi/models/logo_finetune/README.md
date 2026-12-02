# Stable Diffusion Logo Fine-Tune

Generate a single image on an A100.

```sh
bash tianyi/models/logo_finetune/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/logo_finetune/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nicky007/stable-diffusion-logo-fine-tuned/tree/b1ca5cc7fa85f2b4acb6f31650bcb1729ff73a64) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model logo_finetune
```

The archived results give 75/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.64375**. [GenEval protocol](../../../evaluation/geneval/README.md)
