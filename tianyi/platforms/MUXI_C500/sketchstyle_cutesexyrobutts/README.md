# Sketchstyle Cutesexyrobutts on MetaX C500

This Stable Diffusion model generates sketch-style images from text.
The launcher downloads the [published weights and VAE](https://huggingface.co/cosc/sketchstyle-cutesexyrobutts/tree/b564934fb0f65ce5c47e51a44cfa47681323558d)
from Hugging Face on first use.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The launcher selects the A100 random stream and reuses the
[A100 settings](../../../models/sketchstyle_cutesexyrobutts/config.json),
including the negative prompt. Inference uses FP16, 512 × 512 pixels,
30 Euler Ancestral steps and guidance 7.

```bash
tianyi/platforms/MUXI_C500/sketchstyle_cutesexyrobutts/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sketchstyle_cutesexyrobutts/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and seeds 42–141. Generation and scoring run on the same card.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sketchstyle_cutesexyrobutts
```
