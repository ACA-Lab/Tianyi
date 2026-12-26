# Anything F222 Elysium on MLU590

[Anything F222 Elysium](https://huggingface.co/NUROISEA/anything-mix/tree/51922d3ab66fa195877d4caba8a0bdcec955996a) is a Stable Diffusion merge for anime portraits. The first run downloads the weights from Hugging Face.

## Inference

The 512 × 768 preset uses 20 Euler steps and guidance 7. CLIP skip 2 selects the penultimate text layer (`clip_skip=1` in Diffusers). The VAE decodes in FP32.

```sh
bash tianyi/platforms/MLU_590/anything_f222_elysium/run.sh \
    --prompt 'a portrait of an archer in a pine forest' --seed 42 --output /outputs/anything_f222_elysium/sample.png
```

## GenEval

The [GenEval evaluator](../../../../evaluation/geneval/README.md) uses the [same settings](../../../models/anything_f222_elysium/config.json) for the first 100 prompts, with one image per prompt and seeds 42–141. The detector runs on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model anything_f222_elysium
```

The score is saved to `outputs/anything_f222_elysium/geneval100-mlu590/geneval_metrics.json`.
