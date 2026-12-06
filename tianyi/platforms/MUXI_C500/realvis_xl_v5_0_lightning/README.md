# RealVisXL v5.0 Lightning on MetaX C500

RealVisXL v5.0 Lightning is an SDXL checkpoint for few-step photorealistic generation. C500 uses the same FP16 weights as A100 and the VAE decodes in FP32. It generates 1024 × 1024 images with five DPM++ SDE steps, Karras sigmas, and guidance 1.5. The runner downloads the pinned checkpoint on first use. [RealVisXL v5.0 Lightning weights](https://huggingface.co/SG161222/RealVisXL_V5.0_Lightning/tree/f4454158cedaab9f0688c199561d6c92525f3a85)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/realvis_xl_v5_0_lightning/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/realvis-lightning.png
```

## Evaluation

C500 and A100 both scored **0.84375** on the 100-prompt GenEval run. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v5_0_lightning
```
