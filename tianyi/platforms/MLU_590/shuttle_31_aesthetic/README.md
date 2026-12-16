# Shuttle 3.1 Aesthetic on MLU590

Shuttle 3.1 Aesthetic is a FLUX text-to-image model that generates an image in
four steps. It runs in BF16 on one MLU590. Model CPU offload keeps inactive
components in host memory and moves each component to the card for inference.

## Inference

Run from the repository root. The first run downloads the
[Shuttle checkpoint](https://huggingface.co/shuttleai/shuttle-3.1-aesthetic/tree/6e1883042a221853a4b8a89cd6b563bcfe784741)
from Hugging Face. Both platforms use the [same settings](../../../models/shuttle_31_aesthetic/config.json)
for 1024 × 1024 images, guidance 3.5, a 256-token T5 limit and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/shuttle_31_aesthetic/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/shuttle_31_aesthetic/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shuttle_31_aesthetic
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator counted 77/80 single-object and 13/20 two-object matches
for MLU590. Mean accuracy was **0.80625** on MLU590 and **0.7875** on A100.
