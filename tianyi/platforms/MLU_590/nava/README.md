# NAVA on MLU590

[NAVA](https://github.com/ernie-research/NAVA) generates synchronized video and sound from a text prompt. Each MP4 contains 145 frames at 1280 × 704 and 24 fps, with stereo audio at 16 kHz.

## Inference

The [shared runner](../../../models/nava/infer.py) downloads the [FP8 checkpoint and encoders](https://huggingface.co/baidu/NAVA/tree/16c20287c79c0085ebc8213ca7894701948891f0). The MLU decodes FP8 weights for BF16 computation and runs FlashAttention 2. Both platforms use 50 UniPC steps with video guidance 3 and audio guidance 2.

```sh
bash tianyi/platforms/MLU_590/nava/run.sh \
  --prompt "Waves break on a rocky shore" --seed 42 --output /outputs/shore.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores the video track for 15 prompts and seeds 42–56. The mean across 16 visual dimensions was **0.582135** on MLU590 and **0.608529** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model nava
```
