# Illustrious EyeSize on MetaX C500

The [EyeSize slider](https://huggingface.co/Emanon14/LoRA) adjusts eye size in illustrations generated with [Illustrious](https://huggingface.co/calcuis/illustrious). The loader uses `EyeSize_XL_Ilst.safetensors` at scale 0.8 with `illustrious_bf16.safetensors` and the [SDXL base configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0).

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/illustrious_eye_size/run.sh \
  --prompt 'a portrait of a violinist, anime illustration' --seed 42 --output /outputs/sample.png
```

Both platforms use a CPU generator, 512 × 512 images, 50 Euler steps and guidance 7.5. C500 fits both FP16 text encoders, the FP16 UNet and the FP32 VAE on one card. CLIP-G computes LayerNorm in FP32. The UNet rounds GroupNorm statistics and convolution products to FP16 before applying the affine terms and biases.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model illustrious_eye_size
```
