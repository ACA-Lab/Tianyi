# HiDream O1 Image Dev 2604 on MetaX C500

HiDream O1 Image Dev 2604 generates images directly in pixel space. It uses the released BF16 checkpoint, the author's 28-step sampler and the MetaX FlashAttention 2 backend. The shared runner resizes the native 2048 × 2048 output to 512 × 512 with Lanczos. [Model](https://modelscope.cn/models/HiDream-ai/HiDream-O1-Image-Dev-2604/files?Revision=9c8580d09f0bacc2f7848732393a991157b7ebd3) · [Sampling settings](../../../models/hidream_o1_dev_2604/config.json)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/hidream_o1_dev_2604/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_o1_dev_2604/bench.png
```

The 100-prompt GenEval run uses guidance 0, the same CPU seed sequence and GPU scoring on both platforms. The archived scores were **0.95** on C500 and **0.975** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hidream_o1_dev_2604
```
