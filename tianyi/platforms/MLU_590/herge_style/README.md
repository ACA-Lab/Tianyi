# Hergé Style on MLU590

[Hergé Style](https://huggingface.co/sd-dreambooth-library/herge-style/tree/33888ec1b1cb44429533e2ce41a9c927c94dff20)
is a DreamBooth checkpoint for clear-line comic illustrations. Start
the prompt with `a photo of sks herge_style`, then describe the scene.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/herge_style/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/herge_style/run.sh \
    --prompt 'a photo of sks herge_style, a red train crossing a bridge in the Alps' \
    --seed 42 --output /outputs/train.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model herge_style
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
