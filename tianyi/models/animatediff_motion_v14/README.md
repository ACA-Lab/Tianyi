# AnimateDiff Motion Adapter v1.4

Sample 8 frames at 512 × 512 on one A100. The archived run used Realistic Vision V5.1, the EMA VAE and 25 DDIM steps in FP32. The output frame rate is 10 fps. The original GIF palette and frame durations are preserved in a lossless RGB MP4. [Motion adapter](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-4/tree/f9c0aa6ac321d5b9de5ade83d37b58550ae197cf) · [Weights and settings](config.json)

```sh
bash tianyi/models/animatediff_motion_v14/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_motion_v14/sample.mp4
```

The complete 15-prompt evaluation scored **0.647012** across the 16 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animatediff_motion_v14
```
