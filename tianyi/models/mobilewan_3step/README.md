# MobileWan (3 steps)

[MobileWan](https://github.com/Qualcomm-AI-Research/mobilewan/tree/89b12e5df0d3c53dd7cec488628f49873117b3f7) replaces Wan2.2's video transformer with a pruned ReHyAT network. This entry uses the distilled checkpoint with the author's three FlowMatch Euler steps, guidance 1 and BF16. It writes 81 frames at 832 × 480 and 16 fps.

## Inference

```bash
bash tianyi/models/mobilewan_3step/run.sh --prompt 'A heron standing by a pond' \
    --seed 42 --output /outputs/heron.mp4
```

The first run downloads the [checkpoint](https://huggingface.co/Qualcomm-AI-Research/mobilewan/tree/02d2d1249ff4bb59017f99a5ec50a93fc9b7b7b4) and the [Wan2.2 text encoder, tokenizer and VAE](https://modelscope.cn/models/Wan-AI/Wan2.2-TI2V-5B-Diffusers/tree/7f40289b8635c09abeaa1319a8ee660c30002205).

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate.py --model mobilewan_3step
```

VBench uses the same 50 prompts and seeds 42–91 as [the 30-step run](../mobilewan/README.md). The two runs use different sampling settings and clip lengths.
