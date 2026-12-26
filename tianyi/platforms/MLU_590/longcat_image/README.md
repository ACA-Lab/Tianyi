# LongCat-Image on MLU590

[LongCat-Image](https://huggingface.co/meituan-longcat/LongCat-Image)
rewrites each prompt before generating a 1344 × 768 image. The text
encoder, transformer and VAE stay on one MLU590 in BF16. Sampling uses
50 flow-matching Euler steps, guidance 4 and CFG renormalization.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).
The first run downloads the checkpoint pinned in [config.json](config.json).

```bash
bash tianyi/platforms/MLU_590/longcat_image/run.sh --prompt 'a wooden bench under a cherry tree' \
    --seed 42 --output /outputs/longcat_image.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and
seeds 42–141. Scoring uses the original prompts.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model longcat_image
```

To score the A100 images with this same detector, copy the A100 run to
`outputs/longcat_image/geneval100` and use the following command.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model longcat_image \
    --score-only outputs/longcat_image/geneval100
```
