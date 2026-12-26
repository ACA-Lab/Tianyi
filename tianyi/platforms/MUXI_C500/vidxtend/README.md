# VidXTend on MetaX C500

VidXTend generates eight new RGB frames from eight input frames and a text prompt. Both platforms use FP16 inference, 50 DDIM steps, guidance 7.5 and eta 1. C500 uses PyTorch scaled dot-product attention with the same conditioning and attention masks. The launcher fetches the [VidXTend pipeline](https://huggingface.co/benjamin-paine/vidxtend/tree/f571250b56dac7f16606c28eb3735933f746dd52) and the [OpenCLIP encoder](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/tree/1c2b8495b28150b8a4922ee1c8edee224c284c0c).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/vidxtend/run.sh \
  --frames /outputs/context/{001,002,003,004,005,006,007,008}.png \
  --prompt 'a cook prepares food items in a metal bowl' \
  --seed 42 --output-dir /outputs/continuation
```

The [MSR-VTT evaluation](../../../../evaluation/msrvtt_vidxtend/README.md) compares the eight generated frames with the eight observed future frames for each of 15 clips.

```sh
python3 -m evaluation.msrvtt_vidxtend.evaluate_MUXIC500
```
