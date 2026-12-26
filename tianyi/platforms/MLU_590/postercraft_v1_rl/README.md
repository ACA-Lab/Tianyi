# PosterCraft-v1 RL on MLU590

[PosterCraft](https://github.com/ephemeral182/PosterCraft) rewrites a poster brief with Qwen3-8B and renders it with a fine-tuned FLUX.1-dev transformer. The entry downloads the pinned [PosterCraft weights](https://huggingface.co/PosterCraft/PosterCraft-v1_RL/tree/236201596c059a90c7396ef6dfac4ae81b2db0ac) and runs the captioner and image generator in BF16. It uses 832 × 1216 output, 28 steps and guidance 3.5. The captioner returns to host memory before image generation.

## Inference

```sh
bash tianyi/platforms/MLU_590/postercraft_v1_rl/run.sh --prompt 'A poster titled "Spring Market" with botanical illustrations' --seed 42 --output /outputs/poster.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model postercraft_v1_rl
```

GenEval sends the first 100 prompts through the same Qwen rewriting step used for single-image inference.
