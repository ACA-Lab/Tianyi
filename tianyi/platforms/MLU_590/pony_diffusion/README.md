# Pony Diffusion on MLU590

[Pony Diffusion](https://huggingface.co/AstraliteHeart/pony-diffusion/tree/7e5678cde31921f43252c69eaf461c1ae9d674ca)
is a tag-based illustration model trained on about 80,000 pony images.
Use short tags for the subject, setting and colors.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/pony_diffusion/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/pony_diffusion/run.sh \
    --prompt 'safe, pony, blue mane, green meadow, wildflowers, sunlight' \
    --seed 42 --output /outputs/meadow.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pony_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
