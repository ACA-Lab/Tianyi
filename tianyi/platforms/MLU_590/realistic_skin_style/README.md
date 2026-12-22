# Realistic Skin Style on MLU590

[Realistic Skin Style](https://huggingface.co/shindi/realistic-skin-style) generates portraits with natural skin texture. The MLU590 runner shares the [checkpoint and sampling settings](../../../models/realistic_skin_style/config.json) with A100. It generates 512 × 512 images in FP16 with 50 DDIM steps and guidance 7.5.

## Inference

Both platforms generate the initial noise on CPU. Run from the repository root. The first launch downloads the model from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/realistic_skin_style/run.sh \
    --prompt 'a portrait of a gardener in afternoon light' --seed 42 \
    --output /outputs/realistic_skin_style/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.45625** on MLU590 and **0.45625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_skin_style
```
