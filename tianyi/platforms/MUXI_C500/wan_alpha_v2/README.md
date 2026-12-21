# Wan-Alpha v2 on MetaX C500

[Wan-Alpha v2](https://huggingface.co/htdong/Wan-Alpha-v2.0) generates transparent video from text. It uses a Gaussian mask to adjust the initial noise. The [A100 settings](../../../models/wan_alpha_v2/config.json) produce 49 frames at 848 × 480 and 16 fps with four UniPC steps, shift 5 and guidance 1.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE`. On first use the launcher downloads the [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B), the Wan-Alpha files and the [LightX2V adapter](https://huggingface.co/Kijai/WanVideo_comfy/tree/main/Lightx2v). It caches the merged weights on disk. One C500 holds 20 transformer blocks and loads the remaining 20 from CPU memory as needed.

```sh
bash tianyi/platforms/MUXI_C500/wan_alpha_v2/run.sh \
  --prompt 'Colorful bubbles float through the air.' --seed 42 --output /outputs/bubbles.mp4
```

The launcher writes the transparent frames to `outputs/bubbles.rgba_frames.zip` and a gray-background preview to `outputs/bubbles.mp4`. The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) scores the previews for 15 prompts.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_alpha_v2
```
