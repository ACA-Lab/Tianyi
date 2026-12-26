# Playground v2 1024px Aesthetic on MLU590

Playground v2 Aesthetic is an SDXL text-to-image model. The launcher downloads the [pinned 1024px checkpoint](https://huggingface.co/playgroundai/playground-v2-1024px-aesthetic/tree/737a24ebe3ae4e5421110879168be188853d86c8). The GenEval run used a 512 × 512 canvas, 50 Euler ancestral steps, guidance 7.5 and seeded CPU noise. The MLU adaptation matches the archived FP16 GroupNorm rounding and keeps decoding in FP32.

```sh
tianyi/platforms/MLU_590/playground_v2_1024px_aesthetic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model playground_v2_1024px_aesthetic
```

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts on CPU. The archived scores were 0.38125 on A100 and 0.40000 on MLU590.
