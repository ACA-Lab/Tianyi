# Diffusion-DPO SDXL on MetaX C500

Diffusion-DPO replaces the SDXL U-Net with one trained on human image
preferences. Following the [author's example](https://huggingface.co/mhdang/dpo-sdxl-text2image-v1/tree/7dfa0df6c53ee22f3ac2b01e409c61aaf6bb36e7),
the pipeline generates a 1024 × 1024 image in 50 Euler steps with guidance 5
and resizes it to 512 × 512 after decoding. The text encoders and U-Net run
in FP16. The VAE decodes in FP32.

## Inference

Set `MUXI_RENDER_DEVICE` to the assigned render node and run from the
repository root. The launcher downloads [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and the [DPO U-Net](https://huggingface.co/mhdang/dpo-sdxl-text2image-v1) on first use.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/dpo_sdxl_text2image_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/dpo_sdxl_text2image_v1/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#diffusion-dpo-sdxl) scores the
resized images for the first 100 prompts. Use the same entry point on A100
to reproduce the author's settings.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dpo_sdxl_text2image_v1
```
