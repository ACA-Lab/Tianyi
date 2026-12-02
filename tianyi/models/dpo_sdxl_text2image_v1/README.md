# Diffusion-DPO SDXL

The DPO release supplies the UNet. The archived A100 run used the two SDXL base text encoders in FP16 and the base's FP16 VAE weights with FP32 decoding. It generated 512 × 512 images with the Euler scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/mhdang/dpo-sdxl-text2image-v1/tree/7dfa0df6c53ee22f3ac2b01e409c61aaf6bb36e7) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Generation settings](config.json)

```bash
bash tianyi/models/dpo_sdxl_text2image_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dpo_sdxl_text2image_v1/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.675**, with 76 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model dpo_sdxl_text2image_v1
```
