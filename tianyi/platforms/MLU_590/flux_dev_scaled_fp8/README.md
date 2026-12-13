# FLUX.1 Dev scaled FP8 on MLU590

[FLUX.1 Dev FP8](https://huggingface.co/black-forest-labs/FLUX.1-dev-FP8/tree/2fcc6a7ddee78972c8834226b37a09cebff1b6de) is a text-to-image model. ComfyUI reads the scale for each FP8 layer and computes in BF16. The [A100 workflow](../../../models/flux_dev_scaled_fp8/workflow.json) generates 1024 × 1024 images with 28 Euler steps, the simple schedule, FLUX guidance 3.5 and CFG 1.

## Inference

Accept the FLUX.1 Dev license on Hugging Face and sign in with `hf auth login`. Run from the repository root to download the [four pinned files](../../../models/flux_dev_scaled_fp8/config.json) and generate one image.

```sh
bash tianyi/platforms/MLU_590/flux_dev_scaled_fp8/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev_scaled_fp8/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates and scores one image per prompt for the first 100 prompts, using seeds 42–141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_dev_scaled_fp8
```
