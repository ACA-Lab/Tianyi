# Paint Journey v2 on MLU590

[Paint Journey v2](https://huggingface.co/FredZhang7/paint-journey-v2/tree/267c3810ed59b61cde4db4f9a6fac78faec159f6)
generates 512 × 512 images from text. The MLU runs the text encoder, UNet
and VAE in FP16. The CPU creates the initial noise from the seed.
Both platforms use the [same settings](../../../models/paint_journey_v2/config.json)
with 50 PNDM steps and guidance 7.5.

## Inference

Run from the repository root. The first run downloads the weights from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/paint_journey_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/paint_journey_v2/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model paint_journey_v2 --full
```
