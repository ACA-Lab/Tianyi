# Diffusion-DPO SD1.5

Diffusion-DPO uses a preference-trained UNet for Stable Diffusion 1.5 text-to-image generation. The launcher downloads the DPO UNet, SD1.5 EMA-only checkpoint, and CLIP encoder and tokenizer used by the shared A100 loader. [DPO UNet](https://huggingface.co/mhdang/dpo-sd1.5-text2image-v1/tree/66867e753736784565604ee38829e5039c8b85e7) · [SD1.5 base](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/dpo_sd15_text2image_v1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/dpo-sd15.png
```

The separate GenEval evaluator uses the same 100 prompts, FP16 components, 512 × 512 resolution, 50 PNDM steps, guidance 7.5 and CPU seeds 42–141 on both platforms. Both sets of archived images scored 0.6625 with the same scorer. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model dpo_sd15_text2image_v1
```
