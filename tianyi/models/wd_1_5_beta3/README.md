# Waifu Diffusion 1.5 Beta 3

The archived A100 run used the released CLIP text encoder and the checkpoint's DPM-Solver multistep scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/waifu-diffusion/wd-1-5-beta3/tree/9c7a5d539bb3e89481d9a6303bdb56cad535f37f) · [Generation settings](config.json)

```bash
bash tianyi/models/wd_1_5_beta3/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wd_1_5_beta3/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.66875**, with 79 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model wd_1_5_beta3
```
