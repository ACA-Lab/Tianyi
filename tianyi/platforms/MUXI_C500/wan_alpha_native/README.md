# Wan-Alpha on MetaX C500

[Wan-Alpha](https://huggingface.co/htdong/Wan-Alpha) generates a foreground video and an opacity mask from text. The native pipeline writes a ZIP of 49 RGBA frames and a gray-background MP4 at 848 × 480 and 16 fps. It uses four UniPC steps, shift 5 and guidance 1.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500). The launcher downloads [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B), the Wan-Alpha adapter and decoder, and [LightX2V](https://huggingface.co/Kijai/WanVideo_comfy/tree/main/Lightx2v). It caches the merged transformer on first use and loads one block at a time on C500.

The sampler uses two lookup tables to match A100 rounding in noise generation and transformer layers. Generate any missing tables once on an A100.

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.wan_alpha_native.capture
```

Place `a100-trig.npz` and `wan-alpha.npz` in `outputs/` on the C500 host. From the repository root, run

```sh
tianyi/platforms/MUXI_C500/wan_alpha_native/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan_alpha_native
```

The standalone [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) scores the RGB previews for 15 prompts. The mean across 16 dimensions was **0.649271** on C500 and **0.618756** in the A100 archive.
