# Segmind Tiny-SD

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and DPMSolverMultistep scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/segmind/tiny-sd/tree/cad0bd7495fa6c4bcca01b19a723dc91627fe84f) · [Generation settings](config.json)

```bash
bash tianyi/models/tiny_sd/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/tiny_sd/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6875**, with 74 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model tiny_sd
```
