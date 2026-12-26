# Basil Mix on MLU590

[Basil Mix](https://huggingface.co/nuigurumi/basil_mix/tree/f2f4a8eb662416f9242e46d6df988157b04c9b7b) is a Stable Diffusion model for realistic portraits. The first run downloads the weights from Hugging Face.

## Inference

The first run also downloads the recommended [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original). The model runs in FP16 and generates 512 × 512 images with 50 PNDM steps and guidance 7.5.

```sh
bash tianyi/platforms/MLU_590/basil_mix/run.sh \
    --prompt 'a portrait in soft afternoon light' --seed 42 --output /outputs/basil_mix/sample.png
```

## GenEval

The [GenEval evaluator](../../../../evaluation/geneval/README.md) uses the [same settings](../../../models/basil_mix/config.json) for the first 100 prompts, with one image per prompt and seeds 42–141. The detector runs on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model basil_mix
```

The score is saved to `outputs/basil_mix/geneval100-mlu590/geneval_metrics.json`.
