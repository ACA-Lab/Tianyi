# SeaArt Furry XL on MetaX C500

[SeaArt Furry XL](https://huggingface.co/SeaArtLab/SeaArt-Furry-XL-1.0) generates illustrations of anthropomorphic characters. The A100 loader uses `furry-xl-4.0.safetensors`, both tokenizers from the same repository and the [SDXL base configuration](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0).

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to the render node assigned to your card. The first run downloads the weights to the Hugging Face cache.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/seaart_furry_xl/run.sh \
  --prompt 'a red fox reading a book in a library' --seed 42 --output /outputs/sample.png
```

The shared configuration uses a CPU generator, 512 × 512 images, 50 Euler steps and guidance 7.5. Both platforms run the denoiser in FP16 and decode in FP32. C500 keeps CLIP-L residuals in FP32, rounds the UNet GroupNorm statistics to FP16 and adds convolution biases after the FP16 projection.

## Evaluation

Follow the [GenEval setup](../../../../evaluation/geneval/README.md) for the prompts and detector weights. The default run generates one image per prompt for the first 100 prompts with seeds 42–141, then scores them on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model seaart_furry_xl
```
