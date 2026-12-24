# LongCat-Image on A100

[LongCat-Image](https://huggingface.co/meituan-longcat/LongCat-Image)
rewrites each prompt before generating a 1344 × 768 image. The text
encoder, transformer and VAE stay on one A100 in BF16. Sampling uses
50 flow-matching Euler steps, guidance 4 and CFG renormalization.

## Inference

Run from the repository root with the [A100 image](../../../dockerfiles/README.md).
The first run downloads the checkpoint pinned in [config.json](config.json).

```bash
bash tianyi/models/longcat_image/run.sh --prompt 'a wooden bench under a cherry tree' \
    --seed 42 --output /outputs/longcat_image.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and
seeds 42–141. Scoring uses the original prompts.

```bash
python3 evaluation/geneval/evaluate.py --model longcat_image
```

For the cross-platform comparison, add `--generate-only` to this command.
Copy the resulting `outputs/longcat_image/geneval100` directory to the MLU
host. In the `MLU_590` checkout, score both sets with the same detector.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model longcat_image \
    --score-only outputs/longcat_image/geneval100
```
