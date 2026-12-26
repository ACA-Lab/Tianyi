# Texture Synthesis SDXL LoRA on MLU590

[Texture Synthesis](https://huggingface.co/dog-god/texture-synthesis-sdxl-lora/tree/ac5f85b58ba61efba677220459dd3aa53f5abbd7) generates top-down views of materials. The launcher downloads the LoRA and [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) from Hugging Face.

## Inference

The [preset](../../../models/texture_synthesis_sdxl_lora/config.json) uses 20 Euler steps, guidance 5 and LoRA scale 1 at 512 × 512. The UNet runs in FP16 and the VAE decodes in FP32.

To reproduce the A100 noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```sh
bash tianyi/platforms/MLU_590/texture_synthesis_sdxl_lora/run.sh \
    --prompt 'Weathered oak boards seen from above' --seed 42 --output /outputs/oak.png
```

## GenEval

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. The CPU scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model texture_synthesis_sdxl_lora
```
