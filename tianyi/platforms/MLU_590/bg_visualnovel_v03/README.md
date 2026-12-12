# BG Visual Novel v0.3 on MLU590

[BG Visual Novel v0.3](https://huggingface.co/vinesmsuic/bg-visualnovel-v03/tree/4fe98d1d8d6b0b518fe40023e1c5c06e171edaa6)
is a checkpoint for visual novel backgrounds based on Anything V3.
Describe a location and its lighting, as in the example below.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/bg_visualnovel_v03/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/bg_visualnovel_v03/run.sh \
    --prompt 'a quiet street at night, warm light through windows, nobody around' \
    --seed 42 --output /outputs/street.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model bg_visualnovel_v03
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
