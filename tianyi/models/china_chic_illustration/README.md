# China Chic Illustration

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/tilake/China-Chic-illustration/tree/d475cefb689b2145d4f6de0a3d24df4cf4b9db25) · [Generation settings](config.json)

```bash
bash tianyi/models/china_chic_illustration/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/china_chic_illustration/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6625**, with 78 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model china_chic_illustration
```
