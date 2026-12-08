# Papercut SDXL on MetaX C500

Papercut SDXL is a LoRA for generating layered paper-cut illustrations from text. The runner downloads the pinned SDXL base and LoRA. Both platforms use 512 × 512 images, 50 Euler steps, CFG 7.5, and CPU seeds. On C500 one UNet downsampling convolution accumulates in FP32 and returns FP16. [SDXL base weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Papercut LoRA](https://huggingface.co/TheLastBen/Papercut_SDXL/tree/b001f28d3913bc1e4a19f2564fa41e39049bec1c)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/papercut_sdxl/run.sh \
  --prompt "A lighthouse by the sea, layered paper cut illustration" \
  --seed 42 --output /outputs/papercut.png
```

## Evaluation

The evaluator scores object presence and counts using the 100 GenEval prompts. C500 scored **0.63750** and A100 scored **0.65000**. [GenEval data and evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model papercut_sdxl
```
