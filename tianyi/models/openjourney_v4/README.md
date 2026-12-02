# Openjourney v4

The archived A100 run used the released Stable Diffusion components and PNDM scheduler. It generated 512 × 512 images in 50 steps with guidance scale 7.5, an empty negative prompt and a seeded CPU generator. The UNet and CLIP encoder ran in FP16, and the VAE decoded in FP32. [Model release](https://huggingface.co/prompthero/openjourney-v4/tree/b195ed2d503f3eb29637050a886d77bd81d35f0e) · [Generation settings](config.json)

```bash
bash tianyi/models/openjourney_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openjourney_v4/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.70625**, with 77 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model openjourney_v4
```
