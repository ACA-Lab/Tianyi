# HiDream O1 Image Dev FP8 on MetaX C500

HiDream O1 Image Dev FP8 generates images directly in pixel space. Both platforms load the FP8 checkpoint into BF16 and run 28 steps with guidance 0 and FlashAttention disabled. They use the same CPU seeds and resize the native 2048 × 2048 result to 1024 × 1024 with Lanczos. [Model](https://modelscope.cn/models/drbaph/HiDream-O1-Image-Dev-FP8/files?Revision=6cfc7861f1e3cfbf22e1eb2f2619005fe9bac0a7) · [Sampling settings](../../../models/hidream_o1_dev_fp8/config.json)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/hidream_o1_dev_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_dev_fp8/bench.png
```

The 100-prompt GenEval run scored **0.99375** on C500 and **0.975** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_o1_dev_fp8
```
