# HY-Motion-1.0 on MetaX C500

HY-Motion produces a full-body animation from a text prompt. The full
checkpoint combines Qwen3-8B and CLIP-L text encoders. It generates
120 motion frames at 30 fps with 50 Euler steps and guidance 5 using the
prompt directly. The output directory contains the native SMPL motion
archive and its metadata.

Run from the repository root with the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The
launcher downloads the [motion checkpoint](https://huggingface.co/tencent/HY-Motion-1.0/tree/620dd559f8d964aac2f82f1204fe6a35ad8ad14d),
[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
and [CLIP-L](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/hy_motion_1_0/run.sh \
  --prompt 'A person raises both hands and then lowers them' \
  --seed 42 --output-dir /outputs/motion
```

The [SSAE evaluation](../../../../evaluation/hy_motion_ssae/README.md)
uses 100 prompts and 324 questions. It renders 16 frames per motion
with Tencent's wooden-mesh viewer and reports the fraction of Yes
answers from Qwen2.5-VL-3B-Instruct.

```sh
python3 -m evaluation.hy_motion_ssae.evaluate_MUXIC500
```
