# Small Stable Diffusion v0

The archived A100 run loaded the released compact UNet, CLIP encoder and VAE in FP16. It generated 512 × 512 images with the checkpoint's DPM-Solver multistep scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/OFA-Sys/small-stable-diffusion-v0/tree/38e10e5e71e8fbf717a47a81e7543cd01c1a8140) · [Generation settings](config.json)

```bash
bash tianyi/models/small_stable_diffusion_v0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/small_stable_diffusion_v0/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.5375**, with 74 of 80 single-object prompts and 3 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model small_stable_diffusion_v0
```
