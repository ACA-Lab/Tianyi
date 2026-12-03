# FLUX.1 Dev scaled FP8

Generate 1024 × 1024 images on one A100 with ComfyUI 0.18.5, 28 Euler steps and the simple schedule. The graph applies FLUX guidance 3.5 and samples at CFG 1 with zeroed negative conditioning. [Checkpoint](https://huggingface.co/black-forest-labs/FLUX.1-dev-FP8/tree/2fcc6a7ddee78972c8834226b37a09cebff1b6de) · [Workflow](workflow.json)

```sh
bash tianyi/models/flux_dev_scaled_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev_scaled_fp8/bench.png
```

GenEval accepted 80/80 single-object images and 16/20 two-object images across 100 prompts. Mean category accuracy was **0.9**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_dev_scaled_fp8
```
