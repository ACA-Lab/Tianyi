# MiniSora DMLab

MiniSora generates unconditional DeepMind Lab clips from noise. Its transformer predicts RGB values directly, so the inference command takes a seed and an output path. [Checkpoint](https://huggingface.co/ramu0e/minisora-dmlab/tree/455228516f3ffa6c278c4334fd711961b5b2c2a0) · [MiniSora pipeline](https://github.com/YN35/minisora/tree/b56d52ccbc3c54a825cd9b5b947b1098e2efb0f3)

```sh
bash tianyi/models/minisora_dmlab/run.sh --seed 42 --output /outputs/minisora_dmlab/sample.mp4
```

Run `M001677-t2v-05` used one A100, FP16, FlashAttention 2 and 28 denoising steps. Each seed from 42 to 56 produced a 20-frame clip at 64 × 64 and 25/3 fps. The 15 frozen VBench prompts label these clips for scoring. The generator receives only the seed. All clips decoded, with a mean of **0.261774** across 16 VBench dimensions. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model minisora_dmlab
```
