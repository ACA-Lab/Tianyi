# Diffusion-DPO SD1.5

The DPO release supplies the UNet. The archived A100 run combined it with the SD1.5 EMA-only single-file checkpoint, the v1 inference configuration and a separate CLIP encoder and tokenizer. It generated 512 × 512 images in FP16 using 50 PNDM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/mhdang/dpo-sd1.5-text2image-v1/tree/66867e753736784565604ee38829e5039c8b85e7) · [SD1.5 base](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) · [Generation settings](config.json)

```bash
bash tianyi/models/dpo_sd15_text2image_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dpo_sd15_text2image_v1/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6625**, with 78 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model dpo_sd15_text2image_v1
```
