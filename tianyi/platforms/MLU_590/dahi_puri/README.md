# Dahi Puri on MLU590

[Dahi Puri](https://huggingface.co/Ducco/Dahi-Puri/tree/8ab3152d6c54c54dab2f55e7bcaf67ec970f5c65)
is a DreamBooth model trained on photos of the Indian snack dahi puri.
The author uses the spelling `ddahi puri` in the training prompt.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/dahi_puri/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/dahi_puri/run.sh \
    --prompt 'A photo of ddahi puri on a plate with mint chutney' \
    --seed 42 --output /outputs/dahi-puri.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model dahi_puri
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
