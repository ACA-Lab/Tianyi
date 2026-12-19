# EchoShot 1.3B on MLU590

[EchoShot](https://github.com/JoHnneyWang/EchoShot/tree/792061cf16ec189920d6290f9158534860a0d454) generates a video in three shots. The runner repeats the prompt for each shot and uses the author’s 10:6:8 allocation. The three decoded segments contain 49, 29 and 41 frames, for 119 frames at 832 × 480 and 16 fps.

## Inference

The first run downloads [EchoShot](https://huggingface.co/JonneyWang/EchoShot) and the [Wan text encoder and VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). Both platforms use [50 steps, guidance 5 and shift 5](config.json). The MLU runs FlashAttention 2 in BF16. The CPU computes the shot positions in double precision.

```sh
bash tianyi/platforms/MLU_590/echoshot/run.sh \
  --prompt 'A person walks through a park' --seed 42 --output /outputs/park.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model echoshot
```

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with seeds 42–56. In both runs the color judge found no bicycle in the sampled frames, so the color score was undefined. The mean across the other 15 dimensions was **0.604327** on MLU590 and **0.631725** on A100.
