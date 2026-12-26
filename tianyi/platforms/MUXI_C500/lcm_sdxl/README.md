# LCM SDXL on MetaX C500

[LCM SDXL](https://huggingface.co/latent-consistency/lcm-sdxl) replaces the
U-Net in [SDXL Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
with a distilled U-Net for fast, text-guided image editing. Both platforms use
Diffusers 0.36 with an FP16 U-Net and FP32 VAE decoding. The pipeline resizes
RGB inputs to 1024 × 1024 with Lanczos and uses four LCM steps, strength 0.5
and guidance 1.5.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select a card.

Example input · [castle.jpg](../../../models/lcm_sdxl/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lcm_sdxl/run.sh \
  --image /workspace/tianyi/models/lcm_sdxl/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model lcm_sdxl
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) compares 50
edits with the source images and instructions. The normalized Judge score was
**0.548** on C500 and **0.534** on A100.
