# MobileWan

MobileWan replaces the Wan2.2 TI2V transformer with a pruned ReHyAT checkpoint. The released checkpoint generates 81 frames at 832 × 480 and 16 fps.

[Author code](https://github.com/Qualcomm-AI-Research/mobilewan/tree/89b12e5df0d3c53dd7cec488628f49873117b3f7) · [MobileWan weights](https://huggingface.co/Qualcomm-AI-Research/mobilewan/tree/02d2d1249ff4bb59017f99a5ec50a93fc9b7b7b4) · [Wan base](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/7f40289b8635c09abeaa1319a8ee660c30002205)

## Inference

The author’s Flow Euler scheduler runs three steps with guidance 1.0. Inference uses BF16 and draws the initial noise on the A100.

```bash
bash tianyi/models/mobilewan/run.sh --prompt "A heron standing by a pond" \
    --output /outputs/mobilewan.mp4
```

## VBench

Generate a clip for each of the 50 fixed prompts and score the [16 VBench dimensions](../../../evaluation/vbench_t2v/README.md). Background consistency is computed one frame at a time.

```bash
python3 -m evaluation.vbench_t2v.evaluate --model mobilewan
```
