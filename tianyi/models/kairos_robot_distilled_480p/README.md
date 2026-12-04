# Kairos Robot 4B 480p Distilled

Generate 640 × 480 video with the [Kairos Robot distilled checkpoint](https://huggingface.co/ACERobotics/kairos-sensenova-robot-4B-480P-distilled). The runner downloads the pinned Kairos, Qwen2.5-VL AWQ and Wan2.1 VAE checkpoints. The original A100 run used BF16, four DMD timesteps and tiled VAE decoding to produce 81 frames at 16 fps.

```bash
bash tianyi/models/kairos_robot_distilled_480p/run.sh \
    --prompt "A robot arm picks up a small red block" --seed 42 \
    --output outputs/robot.mp4
```

The archived run scored **0.630079** across 16 [VBench dimensions](../../../evaluation/vbench_t2v/) using the frozen 15 prompts.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model kairos_robot_distilled_480p
```
