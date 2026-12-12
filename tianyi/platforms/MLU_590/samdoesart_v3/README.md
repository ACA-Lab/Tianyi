# SamDoesArt v3 on MLU590

[SamDoesArt v3](https://huggingface.co/Sandro-Halpo/SamDoesArt-V3/tree/e8829d4fbb6857a53962fc0082e6924a20beef0e)
is a Stable Diffusion illustration model. The author uses
`SamDoesArt` at the start of the prompt to activate the fine-tune.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/samdoesart_v3/config.json) sets
512 × 512 output, 50 DDIM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/samdoesart_v3/run.sh \
    --prompt 'SamDoesArt, a courtyard full of potted plants, afternoon sun' \
    --seed 42 --output /outputs/courtyard.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model samdoesart_v3
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
