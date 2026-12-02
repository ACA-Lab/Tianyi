# Watercolor Style SDXL LoRA

Generate an image on one A100.

```sh
bash tianyi/models/watercolor_style_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/watercolor_style_xl/bench.png
```

The run applied `watercolor_v1_sdxl.safetensors` to SDXL 1.0 and generated 512 × 512 images in FP16 with 50 Euler steps, guidance 7.5 and a CPU generator. The VAE decoded in FP32. [Published adapter](https://huggingface.co/ostris/watercolor_style_lora_sdxl/tree/0b65af0ac64347c8a35b82b4695ef5eadeffd5d7) · [Base checkpoint](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model watercolor_style_xl
```

The archived detector marked 14/80 single-object and 0/20 two-object images correct. The mean category accuracy is **0.0875**. [GenEval protocol](../../../evaluation/geneval/README.md)
