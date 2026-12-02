# LTX-Video 0.9.7 Distilled

Generate 121 frames on one 40 GB A100. The BF16 pipeline takes 7 steps at 448 × 320 and upsamples the latents. A second pass takes 10 steps at 896 × 640 with denoising strength 0.3. Each pass starts from the fixture’s CPU seed. The runner resizes the decoded frames to 704 × 512 and writes the video at 24 fps. [Generation weights](https://huggingface.co/Lightricks/LTX-Video-0.9.7-distilled/tree/057509edea1493cae5e62e9d8f780ebda3fb4333) · [Spatial upscaler](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7/tree/c96c168c2bd8bbc82c9fe8259e5f89f8b2ea293f)

```sh
bash tianyi/models/ltx_video_097_distilled/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_video_097_distilled/sample.mp4
```

All 15 videos in `M001116-t2v-03` decoded successfully. The mean across the 16 VBench dimensions was **0.699829**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model ltx_video_097_distilled
```
