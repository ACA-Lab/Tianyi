# Kolors IP-Adapter Plus on GenEval

Use `experiment/data/reference.png` from the archived run `M001050-kolors-ipplus-geneval100-20261108`. The evaluator verifies the reference hash and downloads the model weights through the inference launcher. GenEval prompts and the detector come from the shared evaluation image.

```bash
python -m evaluation.kolors_ip_adapter_geneval.evaluate --reference /path/to/reference.png
```

The run preserves the first 100 GenEval prompts and uses one reference across 80 single-object and 20 two-object prompts. The archived scores are **0.175** and **0.0**, with a two-category macro mean of **0.0875**. The score measures prompt adherence under that fixed image condition.

[GenEval](https://github.com/djghosh13/geneval) · [Kolors IP-Adapter Plus](https://github.com/Kwai-Kolors/Kolors/tree/master/ipadapter)

## MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/kolors_ip_adapter_plus/README.md)
uses the [author's test portrait](https://github.com/Kwai-Kolors/Kolors/blob/038818d244ed103056abd10f429729a26af4d239/ipadapter/asset/test_ip.jpg).
The evaluator downloads it and generates one 1024 × 1024 image for
each of the 553 prompts, with seeds 42–594. The score is the mean of
the six category accuracies.

```sh
python3 -m evaluation.kolors_ip_adapter_geneval.evaluate_MUXIC500
```

Use `--score-only` to reuse the generated images.

### Matched A100 run

The 100-prompt preset above uses a different portrait, 768 × 768 output
and 30 steps. For a direct comparison, use the same 1024 × 1024, 50-step
entry point on both platforms. Copy the C500 output directory to
`outputs/kolors_ip_adapter_plus/c500/geneval553/` on the A100 host. Generate the
A100 images, then score both sets there with the same evaluator.

```bash
model=kolors_ip_adapter_plus
base="$PWD/outputs/$model"
mkdir "$base/geneval553"
(
  cd "$base/c500/geneval553" || exit 1
  cp -R --parents test_ip.jpg requests.jsonl images/*/metadata.jsonl "$base/geneval553/"
)
TIANYI_OUTPUT_DIR="$base/geneval553" bash scripts/run_a100.sh a100-cu124-kolors-ip-adapter \
  python -m "tianyi.platforms.MUXI_C500.$model.infer" --requests /outputs/requests.jsonl
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only
python3 -m evaluation.geneval.evaluate --model "$model" --full --score-only --output-dir "$base/c500"
```
