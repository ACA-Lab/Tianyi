# AWPortraitCN on MLU590

[AWPortraitCN](https://huggingface.co/Shakker-Labs/AWPortraitCN/tree/40c43f831e0c8c535b4d2bf798e246c4d2efb9c9) is a FLUX.1-dev LoRA for portrait photography. The first run downloads the adapter from Hugging Face and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The MLU runs the active components in BF16 and keeps the others in host memory. A CPU implementation of Philox approximates the initial noise from the A100 generator. Run from the repository root with the shared MLU590 image.

```bash
bash tianyi/platforms/MLU_590/shakker_awportrait_cn/run.sh \
    --prompt 'a portrait in soft window light' --seed 42 --output /outputs/shakker_awportrait_cn/sample.png
```

## GenEval

The evaluator uses the [A100 settings](../../../models/shakker_awportrait_cn/config.json) for the first 100 prompts. It generates one 512 × 512 image per prompt with seeds 42–141, 20 FlowMatch Euler steps and guidance 3.5.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_awportrait_cn
```

The [GenEval](../../../../evaluation/geneval/README.md) detector runs on CPU. It averages the accuracies for 80 single-object prompts and 20 two-object prompts. Results go to `outputs/shakker_awportrait_cn/geneval100-mlu590/geneval_metrics.json`.
