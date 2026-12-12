# A Certain Thing on MLU590

[A Certain Thing](https://huggingface.co/JosephusCheung/ACertainThing/tree/f29dbc8b2737fa20287a7ded5c47973619b5c012)
is an anime illustration model fine-tuned from A Certain Model.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The launcher downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/a_certain_thing/config.json) uses
Euler A, 28 steps, guidance 11 and 512 × 512 output. The published CLIP
configuration already stops at layer 11 of 12 for both the prompt and the
empty negative prompt. A CPU generator supplies the noise.

```sh
bash tianyi/platforms/MLU_590/a_certain_thing/run.sh \
    --prompt 'an autumn garden, falling leaves, blue sky' \
    --seed 42 --output /outputs/garden.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model a_certain_thing
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
