# GenEval100

```bash
python3 evaluation/geneval/evaluate.py --model highrise_mix
```

This command reproduces the A100 evaluation from the repository root. By default it reads the first 100 prompts of the 553-prompt GenEval release in file order. A model can specify its archived row indices in its configuration. The runner generates one image per prompt on a single GPU. Seed `42 + index` gives seeds 42–141. The default subset contains 80 single-object and 20 two-object requests. The Docker build fetches the official dataset and evaluator at the same revision. [GenEval · 2023](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f)

The evaluator sends the full batch to the model's inference script, then runs the official Mask2Former and OpenCLIP evaluator in its scoring image. The overall score is the unweighted mean of the accuracy in each represented category. HighRiseMixV2 scored `(77/80 + 8/20) / 2 = 0.68125` in its archived 100-image run. [Image definitions and versions](../../dockerfiles/README.md)

The default output directory is `outputs/<model>/geneval100/`.

| File | Contents |
| --- | --- |
| `requests.jsonl` | Prompt, seed and output path for each inference request |
| `images/<index>/` | Official metadata and generated PNG |
| `geneval_results.jsonl` | Per-image detections and correctness |
| `geneval_metrics.json` | Evaluated image count, category accuracies and macro average |

For a submission smoke test, `--smoke` runs the same generation and scoring steps for the first prompt. It writes to `geneval-smoke/` separately.

## MLU590

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model dreamlike_diffusion_1_0
```

Build the [shared MLU590 image](../../dockerfiles/README.md#mlu590-images) before the first run. Results go to `outputs/<model>/geneval100-mlu590/`. Flex Redux also downloads its [COCO val2014 references](coco_val2014.jsonl).
