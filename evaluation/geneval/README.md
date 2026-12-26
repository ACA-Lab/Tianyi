# GenEval100

[Dataset selection and metric rationale](../README.md#dataset-and-metric-summaries)

## Reproduce the evaluation

From the repository root, keep the same model and output directory across the two stages. The generation stage starts the model process for the frozen requests. The scoring stage consumes the saved outputs.

```sh
python3 evaluation/geneval/evaluate.py --model highrise_mix --generate-only
python3 evaluation/geneval/evaluate.py --model highrise_mix --score-only
```

- Model launcher and inference profile [`run.sh`](../../tianyi/models/highrise_mix/run.sh) · `a100-cu124`
- Evaluation and scoring [`evaluate.py`](evaluate.py) · [`_detect.py`](_detect.py) · `a100-cu117-eval` scoring profile
- Image versions and runtime dependencies [Docker recipes](../../dockerfiles/README.md) · [Profile configuration](../../scripts/a100_profiles.conf)

For Qwen-Image Q6_K, the batch launcher starts one ComfyUI server and submits the whole request list. Reusing that service avoids restarting it and reloading weights for each image. Keep one inference GPU per archived run.

## Archived protocol and outputs

```bash
python3 evaluation/geneval/evaluate.py --model highrise_mix
```

This command reproduces the A100 evaluation from the repository root. By default it reads the first 100 prompts of the 553-prompt GenEval release in file order. A model can specify its archived row indices in its configuration. The runner generates one image per prompt on a single GPU. Seed `42 + index` gives seeds 42–141. The default subset contains 80 single-object and 20 two-object requests. The Docker build fetches the official dataset and evaluator at the same revision. [GenEval · 2023](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f)

The evaluator sends the full batch to the model's inference script, then runs the official Mask2Former and OpenCLIP evaluator in its scoring image. The overall score is the unweighted mean of the accuracy in each represented category. [HighRiseMixV2 sampling settings](../../tianyi/models/highrise_mix/) · [Image definitions and versions](../../dockerfiles/README.md)

To score images from a previous run, keep its `images/` directory and select the same model and coverage.

```bash
python3 evaluation/geneval/evaluate.py --model highrise_mix --score-only
```

The default output directory is `outputs/<model>/geneval100/`.

| File | Contents |
| --- | --- |
| `requests.jsonl` | Prompt, seed and output path for each inference request |
| `images/<index>/` | Official metadata and generated PNG |
| `geneval_results.jsonl` | Per-image detections and correctness |
| `geneval_metrics.json` | Evaluated image count, category accuracies and macro average |

For a submission smoke test, `--smoke` runs the same generation and scoring steps for the first prompt. It writes to `geneval-smoke/` separately.

## MetaX C500

[Build the C500 image and select a GPU](../../tianyi/platforms/MUXI_C500/README.md#setup), then run the evaluator from the repository root.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model highrise_mix
```

Use `--score-only` to rescore saved images. For a 553-prompt run, pass `--full` during both generation and scoring. See the [model-specific C500 commands and results](MUXI_C500.md).

## MLU590

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model highrise_mix
```

Build the [shared MLU590 image](../../dockerfiles/README.md#mlu590-images) before the first run. Results go to `outputs/<model>/geneval100-mlu590/`. Flex Redux also downloads its [COCO val2014 references](coco_val2014.jsonl).

To evaluate Stable Diffusion 3.5 Large on all 553 prompts, run

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model stable_diffusion_3_5_large --full
```

This run uses seeds 42–594 and averages the six category accuracies. Results go to
`outputs/stable_diffusion_3_5_large/geneval553-mlu590/`. Rebuild the shared image
if it predates `--full` so the color classifier uses the same GELU activation as A100.
