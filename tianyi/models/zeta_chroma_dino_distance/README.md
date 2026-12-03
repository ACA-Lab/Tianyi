# Zeta-Chroma Base DINO Distance

Generate an image on one A100 with the published `zeta-chroma-base-x0-pixel-dino-distance.safetensors` checkpoint. The archived ComfyUI run used 1024 × 1024 pixels, 50 Euler steps, guidance 4, the simple schedule and the BF16 Qwen3-4B text encoder. The sampler emits three RGB channels directly. Its output is mapped from [−1, 1] to [0, 1] before saving. [Checkpoint](https://huggingface.co/lodestones/Zeta-Chroma/tree/3a76053a0a4ce9b53c8c76739cccf91f69af2910) · [Workflow](workflow.json)

```sh
bash tianyi/models/zeta_chroma_dino_distance/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/zeta_chroma_dino_distance/bench.png
```

GenEval accepted 77/80 single-object and 19/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.95625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model zeta_chroma_dino_distance
```
