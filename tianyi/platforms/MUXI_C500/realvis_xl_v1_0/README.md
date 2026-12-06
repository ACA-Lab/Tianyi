# RealVisXL v1.0 on MetaX C500

RealVisXL v1.0 is an SDXL checkpoint for photorealistic text-to-image generation. C500 uses the same FP16 weights as A100 with 1024 × 1024 images, 30 DPM++ SDE steps with Karras sigmas, and guidance 7.5. The seed controls the initial noise. The SDE scheduler retains its default noise seed. [RealVisXL v1.0 weights](https://huggingface.co/SG161222/RealVisXL_V1.0/tree/9e0032b3fe49c69cad0c44068f44962436d0f5ed)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the pinned weights on first use. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/realvis_xl_v1_0/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/realvis.png
```

## Evaluation

The 100-prompt GenEval run scored **0.79375** on C500 and **0.825** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v1_0
```
