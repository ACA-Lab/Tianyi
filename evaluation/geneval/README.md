# GenEval

The A100 text-to-image runs use the first 100 of the 553 official GenEval prompts, in file order. This fixed subset compares models on the same object requests and seeds. It covers 80 single-object prompts and 20 two-object prompts. [GenEval dataset and scorer](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f)

Run from the repository root on an NVIDIA GPU host with Docker and NVIDIA Container Toolkit:

```bash
bash evaluation/geneval/generate.sh --model highrise_mix --output-dir outputs/highrise_mix/geneval
bash evaluation/geneval/score.sh --images outputs/highrise_mix/geneval --output-dir outputs/highrise_mix/metrics
```

Generation uses one A100, one image per prompt, and seed `42 + index` starting at zero. Each sample directory contains its official prompt metadata and PNG. For a smoke test use a fresh output directory and add `--count 1` to both commands.

The scoring image includes GenEval, PyTorch 2.0.1 (CUDA 11.7), MMCV 1.7.2, MMDetection 2.28.2 and OpenCLIP 3.3.0. On first use, the scorer downloads Mask2Former from OpenMMLab and the OpenCLIP checkpoint from Hugging Face.

`geneval_results.jsonl` records detections and correctness for each image. `geneval_metrics.json` reports accuracy by category and their unweighted mean. For HighRiseMixV2 the archived 100-image score is `(77/80 + 8/20) / 2 = 0.68125`.
