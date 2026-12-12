# Sketchstyle on MLU590

Sketchstyle is a Stable Diffusion checkpoint for illustrated images. The MLU590 entry uses the published FP16 components and bundled VAE. It shares the A100 benchmark settings of 512 × 512, 30 Euler ancestral steps, guidance 7 and the configured negative prompt. Seeds use the MLU generator. [Checkpoint](https://huggingface.co/cosc/sketchstyle-cutesexyrobutts/tree/b564934fb0f65ce5c47e51a44cfa47681323558d)

## Inference

```sh
tianyi/platforms/MLU_590/sketchstyle_cutesexyrobutts/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sketchstyle_cutesexyrobutts
```
