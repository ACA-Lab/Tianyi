# RealVisXL v3.0 Turbo on MetaX C500

RealVisXL v3.0 Turbo is an SDXL checkpoint for photorealistic generation in a few sampling steps. C500 uses the same FP32 checkpoint as A100 with 1024 × 1024 images, five DPM++ SDE steps with Karras sigmas, guidance 2, and an empty negative prompt. The runner downloads the checkpoint and SDXL model configuration on first use. [RealVisXL v3.0 Turbo weights](https://huggingface.co/SG161222/RealVisXL_V3.0_Turbo/tree/62e0db9120186c08f6e9f1b6bf91ec2964ecbc7a)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/realvis_xl_v3_0_turbo/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/realvis-turbo.png
```

## Evaluation

The 100-prompt GenEval run scored **0.850** on C500 and **0.81875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v3_0_turbo
```
