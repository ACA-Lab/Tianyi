# FLUX.1 Dev scaled FP8 on MetaX C500

This FLUX.1 Dev checkpoint uses scaled FP8 weights for text-to-image generation.
The [A100 workflow](../../../models/flux_dev_scaled_fp8/workflow.json) runs
28 Euler steps at 1024 × 1024 with the simple schedule, FLUX guidance 3.5
and CFG 1.

## Inference

[Build the shared image and select a C500](../whitebox_cartoonizer/README.md#inference).
The first run downloads the [FP8 checkpoint](https://huggingface.co/black-forest-labs/FLUX.1-dev-FP8),
[text encoders](https://huggingface.co/comfyanonymous/flux_text_encoders)
and [VAE](https://huggingface.co/black-forest-labs/FLUX.1-dev) from Hugging Face.
Set `HF_TOKEN` to a token with access to the gated files.

```sh
bash tianyi/platforms/MUXI_C500/flux_dev_scaled_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_dev_scaled_fp8/bench.png
```

## Evaluation

Both platforms scored **0.90** on the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md),
with 80/80 single-object and 16/20 two-object images correct.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev_scaled_fp8
```
