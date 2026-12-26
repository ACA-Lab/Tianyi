# IconsMI App Icons on MLU590

[IconsMI App Icons](https://huggingface.co/artificialguybr/IconsMI-AppIconsModelforSD/tree/9f968d4ef7d6d5615447b2815d5c8e3b516e4062)
generates square app icons from text. Include `IconsMi` in the prompt
and describe the symbol and background you want.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/iconsmi_app_icons/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/iconsmi_app_icons/run.sh \
    --prompt 'IconsMi, a white paper airplane on a blue background, iOS app icon' \
    --seed 42 --output /outputs/airplane.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model iconsmi_app_icons
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
