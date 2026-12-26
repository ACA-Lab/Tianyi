# Stable Diffusion 3.5 Large on MLU590

Stable Diffusion 3.5 Large turns a text prompt into an image using two CLIP
encoders, T5 and a diffusion transformer. The MLU590 and A100 versions share
the [checkpoint and sampling settings](../../../models/stable_diffusion_3_5_large/config.json).

## Inference

Accept the [model license](https://huggingface.co/stabilityai/stable-diffusion-3.5-large/tree/ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f)
and sign in to Hugging Face on the host. The first run downloads the model.
The CPU draws the initial noise from the seed. The MLU runs the model in FP16
at 1024 × 1024 with 28 Flow Match Euler steps, shift 3 and guidance 4.5.

```bash
bash tianyi/platforms/MLU_590/stable_diffusion_3_5_large/run.sh \
  --prompt 'a photo of a bench under a maple tree' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) defaults to the first 100 prompts
and seeds 42–141. The MLU detector scores 80 single-object and 20 two-object
images. The final score is the mean of the two accuracies.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model stable_diffusion_3_5_large
```

To score all 553 prompts, run the full benchmark. The overall score averages
the accuracies of all six categories.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model stable_diffusion_3_5_large --full
```

Each run writes `geneval_metrics.json` under `outputs/stable_diffusion_3_5_large/`
in either `geneval100-mlu590/` or `geneval553-mlu590/`.
