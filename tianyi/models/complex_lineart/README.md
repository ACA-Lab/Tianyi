# Complex Lineart

[Complex Lineart](https://huggingface.co/Conflictx/Complex-Lineart) generates detailed line drawings from text.
The [FP16 pipeline](config.json) uses PNDM at 768 × 768, 50 steps, guidance 7.5 and a CPU noise generator.

## Inference

Run from the repository root. The first run downloads the pinned Diffusers components from Hugging Face.

```bash
bash tianyi/models/complex_lineart/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/complex_lineart/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate.py --model complex_lineart --full
```

This evaluates all 553 [GenEval](../../../evaluation/geneval/README.md) prompts with seeds 42–594.
The generated images and category scores are saved in `outputs/complex_lineart/geneval553/`.
