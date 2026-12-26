# StableSR Turbo on MUXI C500

[StableSR Turbo](https://github.com/IceClear/StableSR) restores low-resolution images with a four-step diffusion sampler. The C500 launcher uses the A100 model configuration, a decoder weight of 0.5 and wavelet color correction. It downloads both [checkpoints from Hugging Face](https://huggingface.co/Iceclear/StableSR/tree/932e2863fb9f40f111d1c03c160a5fc94921cb62). The author code is licensed for non-commercial use.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference). Set `MUXI_RENDER_DEVICE` to your allocated card.

Example input · [bench-128.png](../../../models/stablesr_turbo/bench-128.png)

```bash
bash tianyi/platforms/MUXI_C500/stablesr_turbo/run.sh \
  --image /workspace/tianyi/models/stablesr_turbo/bench-128.png --seed 42 \
  --output /outputs/restored.png
```

## Evaluation

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md#metax-c500)
uses the same 50 images and seeds 42–91 as A100. StableSR receives only the
image and seed. The Judge scores each restored image against the original
editing instruction.

```bash
python3 evaluation/imgedit/evaluate_MUXIC500.py --model stablesr_turbo
```

For PSNR and SSIM on 96 portrait crops, see the separate
[4× portrait benchmark](../../../../evaluation/portrait_sr/README.md#stablesr-turbo).
