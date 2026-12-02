# 7th Heaven Izumi Abyssdiff

The archived A100 run used the UNet and VAE from `7thheaven_izumi_abyssdiff.safetensors` with a separate CLIP encoder. It generated 512 × 512 images in FP16 with 50 DDIM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/jkgirl/7thHeaven_Izumi_abyssdiff/tree/082f181d241b544ba9c35d80d573dbd107586f5e) · [Generation settings](config.json)

```bash
bash tianyi/models/seventh_heaven_izumi_abyssdiff/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/seventh_heaven_izumi_abyssdiff/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.75625**, with 77 of 80 single-object prompts and 11 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model seventh_heaven_izumi_abyssdiff
```
