# FFE-Bench human expressions

The benchmark takes every second row from the 100-row human split of the
released FFE-Bench dataset. It preserves source portraits and expression
labels, with seeds 42 through 91 and strength 1.0.

```bash
python3 -m evaluation.ffe_expression.evaluate --model pixelsmile
```

The frozen ImgEdit Judge rubric scores prompt compliance, visual naturalness,
and physical and detail integrity from the source and edited portraits. The
inference uses each row's expression, while the archived Judge receives the
same rubric text for all 50 pairs. The evaluator reports the mean on the 1–5
scale and divides it by 5.

## MetaX C500

Use the same 50 portraits, expression strengths, seeds and Judge configuration. [C500 inference](../../tianyi/platforms/MUXI_C500/pixelsmile/README.md)

```sh
python3 -m evaluation.ffe_expression.evaluate_MUXIC500 --model pixelsmile
```

[FFE-Bench dataset and license](https://huggingface.co/datasets/PixelSmile/FFE-Bench/tree/74d3312aee2e0bb44b89bf376374a6f7d024ddda)
