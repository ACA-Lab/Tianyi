# Openjourney LoRA on MetaX C500

Openjourney is a Stable Diffusion 1.5 LoRA for generating stylized images from text. The launcher downloads the EMA-only base checkpoint, the CLIP text encoder, and the LoRA. Both platforms use FP16 text encoding and denoising, FP32 VAE decoding, and the same 512 × 512 settings with 50 PNDM steps, CFG 7.5, and CPU seeds. [Openjourney LoRA](https://huggingface.co/prompthero/openjourney-lora/tree/c10e3273eaad90e8713d4d11d434386efa484425) · [Stable Diffusion 1.5 weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) · [CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c/text_encoder)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/openjourney_lora/run.sh \
  --prompt "A small observatory under a starry night sky, painted illustration" \
  --seed 42 --output /outputs/openjourney-lora.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. Both C500 and A100 scored **0.65625**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openjourney_lora
```
