# SegMoE SD 4×2 v0 on MetaX C500

SegMoE combines four Stable Diffusion experts and routes each token through two of them. C500 and A100 use the same sparse UNet and FP16 weights, with the VAE decoder in FP32. The acceptance settings use 512 × 512 output, 50 DDPM steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/segmind/SegMoE-SD-4x2-v0/tree/7a7d12be3031ff5c844c77d695bbe1af036e7b8c)

```sh
bash tianyi/platforms/MUXI_C500/segmoe_sd_4x2_v0/run.sh \
  --prompt 'a photograph of a bookshop at dusk' --seed 42 --output /outputs/bookshop.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.79375** on C500 and **0.81875** on A100. The shared CPU scorer gives **0.79375** on both sets of archived images. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model segmoe_sd_4x2_v0
```
