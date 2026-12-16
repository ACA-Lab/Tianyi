# StableSR Turbo on MUXI C500

[StableSR Turbo](https://github.com/IceClear/StableSR) restores low-resolution images with a four-step diffusion sampler. The C500 launcher uses the A100 model configuration, a decoder weight of 0.5 and wavelet color correction. It downloads both [checkpoints from Hugging Face](https://huggingface.co/Iceclear/StableSR/tree/932e2863fb9f40f111d1c03c160a5fc94921cb62). The author code is licensed for non-commercial use.

## Inference

Build the shared image from the repository root. Set `MUXI_RENDER_DEVICE` to your allocated card and place the input in `outputs/input.png`.

```bash
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/stablesr_turbo/run.sh \
    --image /outputs/input.png --seed 42 --output /outputs/restored.png
```

## Evaluation

The [4× portrait benchmark](../../../../evaluation/portrait_sr/) downloads 96 Wikimedia Commons portraits. It reduces each 512 × 512 crop to 128 × 128 and measures full-frame RGB PSNR and SSIM after restoration.

```bash
python3 -m evaluation.portrait_sr.evaluate_MUXIC500 --model stablesr_turbo
```
