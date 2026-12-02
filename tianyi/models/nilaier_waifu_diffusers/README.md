# Nilaier Waifu Diffusers

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Nilaier/Waifu-Diffusers/tree/18564cece2475437b1182218562d482e54522931) · [Generation settings](config.json)

```bash
bash tianyi/models/nilaier_waifu_diffusers/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nilaier_waifu_diffusers/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.63125**, with 73 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model nilaier_waifu_diffusers
```
