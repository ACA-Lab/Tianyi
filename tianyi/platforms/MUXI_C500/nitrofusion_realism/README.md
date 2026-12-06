# NitroSD-Realism on MetaX C500

NitroSD-Realism is a distilled SDXL model for one-step text-to-image generation. C500 shares the A100 FP16 weights and shifted LCM scheduler, using 1024 × 1024 output and guidance 0. The C500 adapter accumulates one U-Net downsampling convolution in FP32 and returns its output in FP16. [Published NitroFusion weights](https://huggingface.co/ChenDY/NitroFusion/tree/ce7256bf7c74b3968279921d1267797525c31d28) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned U-Net and SDXL base components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/nitrofusion_realism/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

On the same 100 GenEval prompts, the mean category accuracy was **0.8500** on C500 and **0.89375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nitrofusion_realism
```
