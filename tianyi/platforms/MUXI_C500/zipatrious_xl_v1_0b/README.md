# Zipatrious XL v1.0b on MetaX C500

Zipatrious XL v1.0b is an SDXL checkpoint for photorealistic images. C500 and A100 load the same FP16 weights and generate 512 × 512 images with 50 Euler steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator. C500 computes 16 qualified UNet convolutions in FP32 and returns FP16 activations.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned single-file checkpoint and SDXL configuration on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/deadman44/SDXL_Photoreal_Merged_Models/tree/908b950d7f8e061c86aecf6adf8f0a59cc8ad829)

```sh
bash tianyi/platforms/MUXI_C500/zipatrious_xl_v1_0b/run.sh \
  --prompt 'a photograph of an old stone bridge on a cloudy morning' --seed 42 --output /outputs/bridge.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.80000** on both platforms. The shared CPU scorer gives **0.80000** on the C500 images and **0.77500** on the A100 images. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model zipatrious_xl_v1_0b
```
