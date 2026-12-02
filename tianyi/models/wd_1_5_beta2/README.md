# Waifu Diffusion 1.5 Beta 2

The archived A100 run used the released CLIP text encoder and the checkpoint's PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/waifu-diffusion/wd-1-5-beta2/tree/e21f3ff25b90018dedfaf0ec5de3467811073df9) · [Generation settings](config.json)

```bash
bash tianyi/models/wd_1_5_beta2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wd_1_5_beta2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6625**, with 78 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model wd_1_5_beta2
```
