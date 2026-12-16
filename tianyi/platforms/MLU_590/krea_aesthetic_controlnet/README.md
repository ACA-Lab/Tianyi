# KREA Aesthetic ControlNet on MLU590

[KREA Aesthetic ControlNet](https://huggingface.co/krea/aesthetic-controlnet/tree/ed3b66ba613da7d04ac0f86eb1f313564ba68d70) guides text-to-image generation with edges from the author's `krea.jpg`. The [A100 loader](../../../models/krea_aesthetic_controlnet/infer.py) resizes it to 768 × 768 and applies Canny thresholds of 100 and 200.

## Inference

The launcher downloads the model and reference image from Hugging Face. Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) for the initial noise. Both platforms use FP16, 20 Euler ancestral steps, guidance 4 and ControlNet scale 1. The MLU adapter approximates the CUDA noise added at each step.

```sh
bash tianyi/platforms/MLU_590/krea_aesthetic_controlnet/run.sh \
    --prompt 'a photo of a bench' --seed 42 \
    --output /outputs/krea_aesthetic_controlnet/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) keeps the Canny image fixed across 100 prompts with seeds 42–141. The CPU scorer counted 43/80 single-object and 8/20 two-object matches on each platform, for a mean of **0.46875**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model krea_aesthetic_controlnet
```
