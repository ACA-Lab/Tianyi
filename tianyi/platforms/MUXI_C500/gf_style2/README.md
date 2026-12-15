# Gf_style2 on MetaX C500

Gf_style2 is a Stable Diffusion checkpoint for Chinese fantasy illustrations.
The first run downloads [Gf_style2.ckpt](https://huggingface.co/xiaolxl/Gf_style2/tree/0ba97a9f34fd7eac063e6075dd7579fbf7a19620)
and the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) from Hugging Face.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Run from the repository root.

```bash
bash tianyi/platforms/MUXI_C500/gf_style2/run.sh \
  --prompt 'a mountain pavilion above a sea of clouds' --seed 42 \
  --output /outputs/gf_style2/example.png
```

The [sampler settings](config.json) use 50 DPM++ SDE Karras steps at 768 × 768
with guidance 7.5. The text encoder and U-Net use FP16. The checkpoint’s
VAE decodes in FP32. The negative prompt is empty.

## Evaluation

Run all 553 prompts with [GenEval](../../../../evaluation/geneval/README.md#gf_style2).

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model gf_style2 --full
```

Images and scores go to `outputs/gf_style2/geneval553_muxic500/`.
Use `--score-only` to rescore those images.
