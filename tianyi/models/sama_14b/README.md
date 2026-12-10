# SAMA-14B

Example input · [mug-motion.mp4](mug-motion.mp4)

```sh
GPU_ID=0 tianyi/models/sama_14b/run.sh --source /workspace/tianyi/models/sama_14b/mug-motion.mp4 \
  --prompt 'Replace the mug with a red flower.' --seed 42 \
  --output /outputs/edited.mp4
```

The sampler uses up to 49 source frames, 50 denoising steps, and tiled decoding
on one A100. The [SAMA checkpoint](https://huggingface.co/syxbb/SAMA-14B) and
[Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) are downloaded from
Hugging Face.

```sh
GPU_ID=0 python3 -m evaluation.sama_reco_bench.evaluate
```

The evaluation uses 20 cases from [ReCo-Bench](https://huggingface.co/datasets/HiDream-ai/ReCo-Bench),
with five each for add, remove, replace and style. It averages CLIP ViT-L/14
cosine similarity between the edit instruction and eight generated frames per
case. The archived score was **0.212455** for this frame-text alignment proxy.
