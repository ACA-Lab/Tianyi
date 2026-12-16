# Z-Image-Turbo-Art on MetaX C500

[Z-Image-Turbo-Art](https://huggingface.co/wikeeyang/Z-Image-Turbo-Art)
generates illustrations from text. The launcher loads the author's BF16
transformer and the [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
text encoder, tokenizer, scheduler and VAE from Hugging Face.
The [A100 settings](../../../models/z_image_turbo_art/config.json) use
9 FlowMatch Euler steps, guidance 1 and 1024 × 1024 images.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. Place the [A100 lookup table](../pyramid_flow_sd3/README.md#inference)
in `outputs/` once. The sampler uses it to generate the initial FP32
noise from the request seed.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/z_image_turbo_art/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and device seeds 42–141. The CPU evaluator averages the single-object
and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_art
```
