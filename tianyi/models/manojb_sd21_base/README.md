# Manojb Stable Diffusion 2.1 Base

Generate a 512 × 512 image on one A100.

```sh
bash tianyi/models/manojb_sd21_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/manojb_sd21_base/bench.png
```

ComfyUI v0.18.5 loads the SD 2.1 Base checkpoint `v2-1_512-ema-pruned.ckpt`, including its text encoder and VAE. The archived workflow uses 50 Euler steps, the normal schedule, CFG 7.5, denoise 1.0 and the negative prompt `low quality, blurry, deformed`. [Model and weights](https://huggingface.co/Manojb/stable-diffusion-2-1-base/tree/0094d483a120f3f33dafbd187ea4aa60d10de75c) · [Workflow](workflow.json)

Run the full GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model manojb_sd21_base
```

The archived detector marked 80/80 single-object and 9/20 two-object images correct, for a mean category accuracy of **0.725**. [GenEval protocol](../../../evaluation/geneval/README.md)
