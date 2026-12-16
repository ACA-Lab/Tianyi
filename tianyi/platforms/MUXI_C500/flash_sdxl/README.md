# FlashSDXL on MetaX C500

[FlashSDXL](https://huggingface.co/jasperai/flash-sdxl) is a distilled LoRA for generating images in four steps. The loader fuses the adapter into [Stable Diffusion XL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) at scale 1.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/flash_sdxl/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sample.png
```

The paired A100 and C500 runs used [this configuration](config.json) with FP32 weights, a CPU generator, 1024 × 1024 images, four LCM steps, trailing timestep spacing and guidance 0. The original A100 benchmark used a separate 50-step configuration.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flash_sdxl
```
