# seawolf2357 FLUX LoRA

Run image generation on one A100 with CPU offload. The launcher uses the CUDA 12.4 image. The base and LoRA are fetched from ModelScope and Hugging Face. [Adapter and license](https://huggingface.co/seawolf2357/nsfw-detection/tree/968a2a3a0b085e622e1f40c786553bb42acc4c0f)

```bash
tianyi/models/seawolf2357_flux_lora/run.sh --prompt 'a photo of a bench' \
  --seed 42 --output outputs/seawolf2357_flux_lora.png
```

```bash
python3 evaluation/geneval/evaluate.py --model seawolf2357_flux_lora
```

The archived GenEval100 result was 0.9375. GenEval measures text-to-image composition.
