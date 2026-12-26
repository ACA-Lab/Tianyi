# AnyLORA on MLU590

[AnyLORA](https://huggingface.co/emilianJR/AnyLORA/tree/dde42eab4b5243372460fe0724cec36a7ee220eb)
is an anime-style Stable Diffusion checkpoint designed as a base for LoRA
training. The example runs the complete checkpoint on its own.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/anylora/config.json) sets
512 × 512 output, 50 PNDM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/anylora/run.sh \
    --prompt 'a lighthouse on a snowy cliff, anime landscape, moonlit sea' \
    --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model anylora
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
