# Fantassified Icons v2 on MLU590

Fantassified Icons v2 draws fantasy game icons on simple backgrounds.
The [A100 configuration](../../../models/fantassified_icons_v2/config.json) loads the [published Diffusers components](https://huggingface.co/proximasanfinetuning/fantassified_icons_v2/tree/0e24eb05fe95b9acdff7cd1a16a2cd6928646d12) in FP16. The sampler uses DPM-Solver++ with the second-order midpoint method for 50 steps.

## Inference

Run from the repository root. The first run downloads the weights from Hugging Face.
The CPU creates the initial noise from the seed. MLU590 generates a 512 × 512 image with guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/fantassified_icons_v2/run.sh \
    --prompt 'a fantasy inventory icon of a brass telescope' --seed 42 --output /outputs/fantassified_icons_v2/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and seeds 42–141.
The CPU detector scores the 80 single-object and 20 two-object images separately.
The final score is the mean of the two accuracies. A100 and MLU590 both scored **0.43125**.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model fantassified_icons_v2
```

Results are written to `outputs/fantassified_icons_v2/geneval100-mlu590/geneval_metrics.json`.
