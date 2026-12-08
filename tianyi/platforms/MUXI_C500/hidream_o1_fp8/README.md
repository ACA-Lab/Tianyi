# HiDream O1 Image FP8 on MetaX C500

HiDream O1 Image FP8 is a pixel-space text-to-image model. Both platforms load the released FP8 checkpoint into BF16 and use the archived attention path with FlashAttention disabled. The sampler generates 2048 × 2048 images with 50 FlowUniPC steps, shift 3, guidance 5 and seeded CPU noise. [Model](https://modelscope.cn/models/drbaph/HiDream-O1-Image-FP8/files?Revision=6a5276e70f621a37e88d8d1a73cf028d2f3afbc4) · [Sampling settings](../../../models/hidream_o1_fp8/config.json)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/hidream_o1_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_fp8/bench.png
```

Both platforms used GPU scoring on the same 100 GenEval prompts and scored **0.96875**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_o1_fp8
```
