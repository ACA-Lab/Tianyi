# SAMA-14B on Ascend 910B

The first run downloads [SAMA-14B](https://huggingface.co/syxbb/SAMA-14B/tree/a91358332decca9adc7d0b77dc9345629cbf0852) and [Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4). The example edits up to 49 frames in 50 steps.

```bash
bash tianyi/platforms/Ascend_910B/sama_14b/run.sh \
    --source /workspace/tianyi/models/sama_14b/mug-motion.mp4 \
    --prompt 'Replace the mug with a red flower.' --seed 42 --output /outputs/edited.mp4
```

```bash
python3 -m evaluation.sama_reco_bench.evaluate_ascend910b
```

Across 20 [ReCo-Bench](https://huggingface.co/datasets/HiDream-ai/ReCo-Bench/tree/e651511cd5ae39a493822755331613c77135c6a5) edits, mean [CLIP](https://huggingface.co/openai/clip-vit-large-patch14/tree/e9dc81c5b40afe41c7c6034bd3cecac7b9d7cb0f) similarity over eight frames per edit was **0.211567** on 910B and **0.212455** on A100.
