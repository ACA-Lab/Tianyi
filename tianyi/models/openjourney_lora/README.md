# Openjourney LoRA

The archived A100 run loaded the released Openjourney adapter at its default strength on the Stable Diffusion v1.5 EMA-only checkpoint. It used a separate CLIP encoder, FP16 denoising and FP32 VAE decoding. Images were generated at 512 × 512 with 50 PNDM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/prompthero/openjourney-lora/tree/c10e3273eaad90e8713d4d11d434386efa484425) · [Generation settings](config.json)

```bash
bash tianyi/models/openjourney_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/openjourney_lora/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.65625**, with 77 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model openjourney_lora
```
