# VOXO on MLU590

[VOXO](https://huggingface.co/junjuice0/VOXO/tree/06d7ff684fb153a743891b8c5a3a8b8c77f4c15b)
is a merged Stable Diffusion checkpoint for anime illustrations.
The A100 and MLU590 runners use the base release with an empty negative
prompt. No textual inversion embeddings are needed.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the weights from Hugging Face and loads them in FP16.
The [A100 configuration](../../../models/voxo/config.json) sets
512 × 512 output, 50 DDIM steps and guidance 7.5. A CPU generator supplies
the initial noise.

```bash
bash tianyi/platforms/MLU_590/voxo/run.sh \
    --prompt 'a small bookshop on a rainy afternoon, anime background' \
    --seed 42 --output /outputs/bookshop.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model voxo
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged with seeds 42–141. The CPU detector scores 80 single-object and
20 two-object prompts. Each group contributes half of the final score.
