# Holodayo XL 2.1 on MLU590

[Holodayo XL 2.1](https://huggingface.co/yodayo-ai/holodayo-xl-2.1/tree/c14002737ec878c59da83d5657060e0993dfdb24)
is an SDXL model for anime illustrations. The A100 and MLU590 launchers
use the same [configuration](../../../models/holodayo_xl_2_1/config.json)
and the Euler ancestral scheduler supplied with the model.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the model components from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/holodayo_xl_2_1/run.sh \
  --prompt 'a small bookstore on a rainy evening, anime illustration' \
  --seed 42 --output /outputs/holodayo.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) renders the first 100 prompts
at 1024 × 1024 with 28 steps and guidance 7. CPU seeds 42–141 control both
the initial noise and the noise added at each step.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model holodayo_xl_2_1
```
