# TensorArt Stable Diffusion 3.5 Medium Turbo on MLU590

[TensorArt](https://huggingface.co/tensorart/stable-diffusion-3.5-medium-turbo/tree/e89195b004b3fb37c1ca7c6be91ff0114b7ccf38)
distilled this text-to-image model from Stable Diffusion 3.5 Medium. The
launcher downloads the full Diffusers checkpoint with two CLIP encoders
and T5 from Hugging Face. No separate LoRA is needed.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The [A100 settings](../../../models/sd_3_5_medium_turbo/config.json) use
1024 × 1024 images, 28 Flow Match Euler steps, shift 3 and guidance 4.5.
The CPU draws the initial noise. The MLU runs the model.

```bash
bash tianyi/platforms/MLU_590/sd_3_5_medium_turbo/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first
100 prompts with seeds 42–141. The MLU scores 80 single-object images and
20 two-object images. The final score averages the two accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd_3_5_medium_turbo
```

Scores are saved in `outputs/sd_3_5_medium_turbo/geneval100-mlu590/geneval_metrics.json`.
