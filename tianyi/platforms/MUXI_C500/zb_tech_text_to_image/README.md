# ZB-Tech Text-to-Image on MetaX C500

This ZB-Tech LoRA generates images from text on Stable Diffusion XL 1.0. The runner downloads the pinned FP16 base and LoRA on first use. It generates 512 × 512 images with 50 PNDM steps, CFG 7.5, and a CPU seed. [SDXL base weights](https://modelscope.cn/models/stabilityai/stable-diffusion-xl-base-1.0) · [ZB-Tech weights](https://huggingface.co/ZB-Tech/Text-to-Image/tree/7f21e47c14713a2e518cebb03de7601fe89a88f4)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/zb_tech_text_to_image/run.sh \
  --prompt "A red teapot on a kitchen table in afternoon light" \
  --seed 42 --output /outputs/zb-tech.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **0.65625** and A100 scored **0.65000**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model zb_tech_text_to_image
```
