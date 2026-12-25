# FLUX.1 Schnell–Dev merged FP8 on MLU590

[FLUX.1 Schnell–Dev merged FP8](https://huggingface.co/drbaph/FLUX.1-schnell-dev-merged-fp8-4step/tree/c8e85d809dfa7132b4e8ec66ec4dda41a32e3077) combines FLUX.1 Schnell and Dev in one checkpoint. It includes the text encoders and VAE. The shared ComfyUI workflow runs 4 Euler steps at 1024 × 1024 with the simple schedule and CFG 1.

## Inference

The launcher downloads the FP8 checkpoint from Hugging Face. The MLU runner uses the [same graph](../../../models/flux_schnell_dev_merged_fp8/workflow.json) and keeps the attention inputs contiguous.

```sh
bash tianyi/platforms/MLU_590/flux_schnell_dev_merged_fp8/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_schnell_dev_merged_fp8/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with seeds 42–141. The score averages accuracy on 80 single-object prompts and 20 two-object prompts.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_schnell_dev_merged_fp8
```
