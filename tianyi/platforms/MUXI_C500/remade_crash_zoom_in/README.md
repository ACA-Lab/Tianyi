# Remade Crash Zoom In on MetaX C500

Crash Zoom In adds a rapid zoom to Wan2.1 image-to-video generation.
Both platforms use the scaled FP8 Wan2.1 I2V 14B checkpoint with FP16
denoising, a BF16 VAE and LoRA strength 1. The frozen evaluation workflow
generates 33 frames at 480 × 320 and 8 fps with 30 Euler steps, the simple
schedule, CFG 6 and flow shift 5.
[Remade Crash Zoom In weights](https://huggingface.co/Remade-AI/Crash-zoom-in/tree/96f8f59bfca64313ad16d7753e78a6b0bda67941)

Run from the repository root with the shared C500 image. The launcher
downloads the pinned model weights and uses the image's FFmpeg to encode
the generated frames.

Example input · [bear.jpg](../../../models/remade_crash_zoom_in/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/remade_crash_zoom_in/run.sh \
  --image /workspace/tianyi/models/remade_crash_zoom_in/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/crash-zoom.mp4
```

The evaluator uses the same 15 reference images, prompts and seeds as
A100. The ten-dimension VBench-I2V proxy was 0.779499 on A100 and
0.779743 on C500. [VBench-I2V dataset and setup](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_crash_zoom_in
```
