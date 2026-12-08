# HiDream O1 Image Dev on MetaX C500

HiDream O1 Image Dev generates images directly in pixel space. C500 uses the released BF16 checkpoint, the author's 28-step sampler and vendor FlashAttention 2. The shared runner resizes the native 2048 × 2048 output to 512 × 512 using Lanczos. [Model](https://modelscope.cn/models/HiDream-ai/HiDream-O1-Image-Dev/files?Revision=07341e6df30eeb4be9a6c261c3243f2333aa3ada) · [Sampling settings](../../../models/hidream_o1_dev/config.json)

Build the shared image, set `MUXI_RENDER_DEVICE` to the allocated render node and run from the repository root. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/hidream_o1_dev/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_dev/bench.png
```

Both platforms evaluate the same 100 GenEval prompts using guidance 0 and the same seeded CPU noise. The archived scores were **1.0** on C500 and **0.975** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_o1_dev
```
