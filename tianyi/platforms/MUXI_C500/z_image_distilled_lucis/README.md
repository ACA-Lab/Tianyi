# Z-Image Distilled Lucis on MetaX C500

Lucis is a distillation LoRA for Z-Image. The launcher uses the shared A100
pipeline with BF16 weights, five denoising steps and guidance 1 at 512 × 512.
The first run downloads the [Z-Image base](https://huggingface.co/Tongyi-MAI/Z-Image/tree/04cc4abb7c5069926f75c9bfde9ef43d49423021)
and the [Lucis LoRA](https://huggingface.co/coolrna/ZIT_LORA/blob/273cb3171ffe2a9fe7337f2aa9b06bccd726ee98/RedCraft-RedZDX-v3-ZIB-Distilled-Lucis-LoRA-r256.safetensors).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the repository
root.

```sh
bash tianyi/platforms/MUXI_C500/z_image_distilled_lucis/run.sh \
  --prompt 'A wooden bench under a flowering tree' --seed 42 \
  --output /outputs/z_image_distilled_lucis/sample.png
```

The [GenEval evaluator](../../../../evaluation/geneval/README.md) uses the
same 100 prompts and seeds as A100. It scores the images with the CPU
detector. The archived C500 score was 0.86875, compared with 0.89375 on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_distilled_lucis
```
