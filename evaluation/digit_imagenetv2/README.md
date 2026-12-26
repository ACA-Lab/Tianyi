# ImageNetV2 evaluation for DiGIT

The evaluator downloads the matched-frequency ImageNetV2 split and prepares
the two sets in [images.jsonl](images.jsonl). The first filename in each class
is the conditioning image and the second is the independent reference.
FID uses Inception Pool3 features. KID averages 100 subsets of size 500 with
seed 42. [ImageNetV2](https://github.com/modestyachts/ImageNetV2)

## MetaX C500

With the shared C500 image and an allocated render node, run from the repository root.

```sh
python3 -m evaluation.digit_imagenetv2.evaluate_MUXIC500
```

Results are written to `outputs/digit_imagenetv2_muxic500/metrics.json`.
Use `--score-only` to evaluate an existing generated set and its references.
[Inference](../../tianyi/platforms/MUXI_C500/digit/README.md)
