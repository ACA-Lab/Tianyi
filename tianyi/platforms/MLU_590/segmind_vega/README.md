# Segmind Vega on MLU590

[Segmind Vega](https://huggingface.co/segmind/Segmind-Vega/tree/7714c4363e5856ff974a4f4b068e8691f26d0b40)
is a compact SDXL model for text-to-image generation. The launcher downloads
the same [Diffusers components](../../../models/segmind_vega/config.json)
as the A100 entry and loads them in FP16. The VAE decodes in FP32.

## Inference

This preset uses 50 Euler steps at 512 × 512, guidance 7.5 and an empty
negative prompt. The CPU draws the initial noise. The model runs on MLU590.

```sh
bash tianyi/platforms/MLU_590/segmind_vega/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) generates one image
per prompt with seeds 42–141. The score averages accuracy on the first
80 single-object and 20 two-object prompts.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model segmind_vega
```
