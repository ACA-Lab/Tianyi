# RealVisXL v2.0 on MetaX C500

RealVisXL v2.0 is an SDXL checkpoint for photorealistic text-to-image generation. C500 uses the A100 inference code and FP32 checkpoint, with 1024 × 1024 images, 25 Euler ancestral steps, guidance 7, and an empty negative prompt. The runner downloads the checkpoint and SDXL model configuration on first use. [RealVisXL v2.0 weights](https://huggingface.co/SG161222/RealVisXL_V2.0/tree/d9133c71c0e66c9bccc315d4c5183f97fc6e1778)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/realvis_xl_v2_0/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/realvis.png
```

## Evaluation

C500 and A100 both scored **0.86875** on the 100-prompt GenEval run. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model realvis_xl_v2_0
```
