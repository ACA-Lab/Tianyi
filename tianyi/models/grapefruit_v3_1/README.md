# Grapefruit v3.1

The A100 evaluation used `grapefruitV3.1.safetensors` with its embedded CLIP encoder, UNet and VAE, along with the SD1.5 Diffusers configuration from ModelScope. It generated 512 × 512 images with 50 DDIM steps and guidance scale 7.5. The pipeline ran in FP16 with FP32 VAE decoding and a seeded CPU generator. [Original checkpoint](https://huggingface.co/iZELX1/Grapefruit/tree/68aae4d5a6261841685a9a2e52d0874d3b2aedd4) · [ModelScope configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/tree/dc983240dd78d8251f6bbad75fd837e54006b3cc) · [Generation settings](config.json)

```bash
bash tianyi/models/grapefruit_v3_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/grapefruit_v3_1/bench.png
```

Run the full 100-prompt GenEval protocol from the repository root. The archived score was **0.725**, with 76 of 80 single-object prompts and 10 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model grapefruit_v3_1
```
