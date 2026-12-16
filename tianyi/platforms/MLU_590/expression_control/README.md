# ExpressionControl on MLU590

ExpressionControl adds facial expressions to FLUX.2 Klein 9B. This example
uses the Happy LoRA at weight 1.0. The model runs in BF16 on one MLU,
with idle components in host memory. The adapter accumulates Qwen3 masked
attention in FP32 and computes rotary frequencies on the CPU.

## Inference

Run from the repository root. Hugging Face access to
[FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)
is required. The first run downloads the base and the
[Happy LoRA](https://huggingface.co/NO8D/ExpressionControl/tree/84eaa1837b0cc47315bb2e887c6fb93b29753854).
The [shared configuration](../../../models/expression_control/config.json)
uses four steps, guidance 1 and 768 × 768 pixels. Philox approximates
the initial CUDA noise.

```bash
bash tianyi/platforms/MLU_590/expression_control/run.sh \
    --prompt 'a close-up portrait of a smiling woman' --seed 42 --output /outputs/expression_control/portrait.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model expression_control
```

[GenEval](../../../../evaluation/geneval/README.md) checks object presence on
100 prompts with seeds 42–141. Both runs scored **1.00000**. The CPU scorer
matched all 80 single-object and 20 two-object prompts. This metric does
not measure facial expression accuracy.
