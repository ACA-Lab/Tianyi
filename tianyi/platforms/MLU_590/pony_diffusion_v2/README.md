# Pony Diffusion v2 on MLU590

[Pony Diffusion v2](https://huggingface.co/AstraliteHeart/pony-diffusion-v2/tree/d0637b00d34c60c722f6a2ca1d4ca2f1f1dd5b78)
extends the training set to about 450,000 pony and animal illustrations.
The author recommends the `safe` tag, as in the example below.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/pony_diffusion_v2/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/pony_diffusion_v2/run.sh \
    --prompt 'safe, pony, red scarf, snow, mountains, pine trees' \
    --seed 42 --output /outputs/mountains.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pony_diffusion_v2
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
