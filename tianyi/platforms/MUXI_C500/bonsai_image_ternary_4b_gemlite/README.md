# Bonsai Image Ternary 4B on MetaX C500

PrismML's text-to-image model packs the transformer into 2-bit weights and
the HQQ text encoder into 4-bit weights. Both run in FP16. The C500 adapter
unpacks one weight group at a time and accumulates the products in FP32.
The VAE decodes in BF16.
[Checkpoint](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-gemlite-2bit/tree/bf047aa80569f193d2c4960033af6ba2629988fa) ·
[PrismML pipeline](https://github.com/PrismML-Eng/image-studio/tree/31b02171634c16b5da0eec6aea075e7489d5fb39/backend_gpu)

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select a card. The first run downloads the checkpoint from Hugging
Face. As on A100, the pipeline uses CPU-seeded noise, four FlowMatch Euler
steps and guidance 1.0 to generate a 1024 × 1024 PNG.

```sh
bash tianyi/platforms/MUXI_C500/bonsai_image_ternary_4b_gemlite/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bonsai.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates and scores one
image per prompt on C500. Both platforms scored **0.84375** on the first
100 prompts with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model bonsai_image_ternary_4b_gemlite
```
