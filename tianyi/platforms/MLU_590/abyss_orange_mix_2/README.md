# AbyssOrangeMix2 on MLU590

[AbyssOrangeMix2](https://huggingface.co/WarriorMama777/AbyssOrangeMix2/tree/a2427a3bfcf8b3a9e47e4eb67ddb307040f01d83) is a Stable Diffusion checkpoint for anime illustrations. The launcher downloads the Diffusers components directly from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/abyss_orange_mix_2/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/abyss_orange_mix_2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/abyss_orange_mix_2/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.69375** on MLU590 and **0.68750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model abyss_orange_mix_2
```
