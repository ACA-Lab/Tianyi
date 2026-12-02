# Realistic Skin Style

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and DDIM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/shindi/realistic-skin-style/tree/cff2f9ef8f8a830697d4003e8eb570bea7985cc6) · [Generation settings](config.json)

```bash
bash tianyi/models/realistic_skin_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/realistic_skin_style/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.45625**, with 61 of 80 single-object prompts and 3 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model realistic_skin_style
```
