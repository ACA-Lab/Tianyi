# Meissonic on MLU590

[Meissonic](https://huggingface.co/MeissonFlow/Meissonic/tree/7ee5068bcebaaf6165e5d77c2969aa3b38e17b38) is a text-to-image model that fills in masked image tokens over several steps. Weights come from Hugging Face on first use.

## Inference

Run from the repository root. Meissonic uses [LAION CLIP ViT-H/14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) to encode the prompt. The text encoder, transformer and image decoder run in FP16.

```bash
bash tianyi/platforms/MLU_590/meissonic/run.sh \
    --prompt 'a green mug on a kitchen table' --seed 42 --output /outputs/meissonic/sample.png
```

## GenEval

The [settings](../../../models/meissonic/config.json) match the A100 benchmark at 512 × 512 with 50 cosine masking steps, guidance 7.5 and seeds 42–141. At this resolution the transformer uses a 16 × 16 grid of image positions.

GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.49375** on MLU590 and **0.48125** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model meissonic
```
