# PixelArtRedmond on MLU590

[PixelArtRedmond](https://huggingface.co/artificialguybr/PixelArtRedmond/tree/33cbdd147b152f816b0b3ac2ba250848fef83576) is a pixel art LoRA for SDXL. The [A100 example](../../../models/pixelart_redmond/config.json) uses the Lite64 weights at scale 1, 20 Euler steps and guidance 5. The output is 512 × 512.

## Inference

Run from the repository root in the shared MLU590 image. The loader downloads [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) from ModelScope and the LoRA from Hugging Face. The MLU runs the FP16 pipeline with FP32 scaling and bias in UNet GroupNorm. Initial noise uses the [shared A100 tables](../chronoedit_14b/README.md#inference).

```sh
bash tianyi/platforms/MLU_590/pixelart_redmond/run.sh \
    --prompt 'pixel art of a lighthouse' --seed 42 --output /outputs/pixelart_redmond/lighthouse.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the original prompts with seeds 42–141. On both platforms the CPU detector counted 6 of 80 single-object images and 0 of 20 two-object images as correct, for a score of **0.0375**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pixelart_redmond
```
