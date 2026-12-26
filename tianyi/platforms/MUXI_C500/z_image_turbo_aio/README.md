# Z-Image Turbo FP8 AIO on MetaX C500

[Z-Image Turbo AIO](https://huggingface.co/SeeSee21/Z-Image-Turbo-AIO)
bundles the FP8 diffusion model, text encoder and VAE in one checkpoint.
The [A100 workflow](../../../models/z_image_turbo_aio/workflow.json)
samples a 768 × 768 image in eight steps, enlarges the latent by 1.5×
and refines it in nine steps at denoise 0.55.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner
downloads the checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/z_image_turbo_aio/run.sh \
  --prompt "A photo of a bench" --seed 42 --output /outputs/bench.png
```

Both stages use the same CPU seed, `res_multistep`, the simple scheduler,
shift 3 and CFG 1. ComfyUI samples in BF16 and saves a 1152 × 1152 PNG.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the final images
for 100 prompts with seeds 42–141. The mean category accuracy was
**0.95000** on C500 and **0.94375** on A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model z_image_turbo_aio
```
