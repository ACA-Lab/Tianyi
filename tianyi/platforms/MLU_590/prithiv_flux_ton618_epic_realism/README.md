# Ton618 Epic Realism on MLU590

[Ton618 Epic Realism](https://huggingface.co/prithivMLmods/Ton618-Epic-Realism-Flux-LoRA/tree/1c5cf898d8d1b1b76c58e80fa38f5947e79838a3) is a FLUX.1-dev LoRA for realistic photographs and dramatic lighting. The first run downloads the adapter from Hugging Face and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The transformer runs in FP16 and the VAE decodes in FP32. Both platforms use CPU-seeded noise. Run from the repository root with the shared MLU590 image.

```bash
bash tianyi/platforms/MLU_590/prithiv_flux_ton618_epic_realism/run.sh \
    --prompt 'a photograph of a hiker beside a glacier at sunrise' --seed 42 --output /outputs/prithiv_flux_ton618_epic_realism/sample.png
```

## GenEval

The evaluator uses the [A100 settings](../../../models/prithiv_flux_ton618_epic_realism/config.json) for the first 100 prompts. It generates one 1024 × 1024 image per prompt with seeds 42–141, 28 FlowMatch Euler steps and guidance 3.5.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_ton618_epic_realism
```

The [GenEval](../../../../evaluation/geneval/README.md) detector runs on CPU. It averages the accuracies for 80 single-object prompts and 20 two-object prompts. Results go to `outputs/prithiv_flux_ton618_epic_realism/geneval100-mlu590/geneval_metrics.json`.
