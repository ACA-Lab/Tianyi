# Playground v2 1024px Aesthetic

Generate an image on one A100.

```sh
bash tianyi/models/playground_v2_1024px_aesthetic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/playground_v2_1024px_aesthetic/bench.png
```

The archived GenEval run loaded the model in FP16 and promoted its VAE to FP32 for decoding. It used Euler ancestral discrete sampling, 50 steps, guidance 7.5 and a CPU random generator at 512 × 512. [Published checkpoint](https://huggingface.co/playgroundai/playground-v2-1024px-aesthetic/tree/737a24ebe3ae4e5421110879168be188853d86c8) · [Sampling parameters](config.json)

Generate and score 100 GenEval images.

```sh
python3 evaluation/geneval/evaluate.py --model playground_v2_1024px_aesthetic
```

The archived detector marked 49/80 single-object and 3/20 two-object images correct. The mean category accuracy is **0.38125**. [GenEval protocol](../../../evaluation/geneval/README.md)
