# Serega Image 1 Mini on MLU590

[Serega Image 1 Mini](https://huggingface.co/JuicesAI/serega-image-1-mini) is a DCGAN that generates 64 × 64 RGB portraits from random noise. Each seed selects one 128-dimensional input. The CPU draws the noise and the generator runs in FP32 on MLU590.

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the checkpoint from Hugging Face and verifies its SHA-256 hash.

```bash
bash tianyi/platforms/MLU_590/serega_image_1_mini/run.sh --seed 42 --count 4
```

The four PNGs appear in `outputs/serega_image_1_mini/`. Increase `--count` to generate more portraits with consecutive seeds.

## Evaluation

```bash
python3 evaluation/serega_distribution/evaluate_MLU590.py --model serega_image_1_mini
```

The evaluator uses seeds 42–141, downloads 13 Wikimedia Commons photos and verifies the [reference crops](../../../../evaluation/serega_distribution/references.json). CPU Clean-FID 0.1.35 writes FID and KID to `outputs/serega_image_1_mini/distribution-mlu590/metrics.json`. Use `--score-only` to reuse the generated PNGs. The reference set is small, so use these scores only for comparing runs of this model.
