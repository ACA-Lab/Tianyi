# DrBaph Z-Image-Turbo FP8 on MetaX C500

DrBaph Z-Image-Turbo FP8 generates images from text on one C500. The
[A100 workflow](../../../models/drbaph_z_image_turbo_fp8/workflow.json) loads the
[FP8 transformer](https://huggingface.co/drbaph/Z-Image-Turbo-FP8/tree/935d8c79249cdf6053daa13c37bf8246e0f7d8f6),
[Qwen3-4B text encoder](https://huggingface.co/Comfy-Org/Z-Image/tree/94d47a468ec820d29a5dc09d4642539d76d49542/split_files/text_encoders)
and [VAE](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6/vae)
on first use. ComfyUI uses BF16 for inference on C500.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The sampler runs
50 Euler steps at 512 × 512 with the simple schedule, CFG 7.5 and zeroed
negative conditioning.

```sh
bash tianyi/platforms/MUXI_C500/drbaph_z_image_turbo_fp8/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md)
with CPU seeds 42–141. Mean category accuracy was **0.83125** on C500 and
**0.80625** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model drbaph_z_image_turbo_fp8
```
