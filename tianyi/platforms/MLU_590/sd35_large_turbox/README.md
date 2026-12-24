# TensorArt SD3.5 Large TurboX on MLU590

[TurboX](https://huggingface.co/tensorart/stable-diffusion-3.5-large-TurboX/tree/23edf37b1f32734c2a2fdb4374b35bf9c76a063c)
is an eight-step text-to-image model based on Stable Diffusion 3.5 Large.
The launcher downloads the complete Diffusers checkpoint from Hugging Face.
It already includes the TurboX weights, so skip the separate LoRA.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The [A100 configuration](../../../models/sd35_large_turbox/config.json) sets
768 × 1024 pixels, Flow Match Euler with shift 5 and guidance 1.5.
The MLU draws the noise and uses FP16 weights. T5 keeps its feed-forward output projections in FP32.
Idle components move to CPU memory to make room for the next one.
VAE tiling is enabled, as on A100.

```bash
bash tianyi/platforms/MLU_590/sd35_large_turbox/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) generates one
image per prompt with seeds 42–594 and scores the images on MLU590.
The score averages accuracy over six categories across all 553 prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_large_turbox --full
```

See `outputs/sd35_large_turbox/geneval553-mlu590/geneval_metrics.json` for the results.
