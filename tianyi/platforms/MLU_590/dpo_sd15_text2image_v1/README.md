# Diffusion-DPO SD 1.5 (M001263)

[Diffusion-DPO](https://huggingface.co/mhdang/dpo-sd1.5-text2image-v1) fine-tunes the Stable Diffusion 1.5 UNet on pairs of images ranked by people. MLU590 uses the [same base checkpoint, UNet and CLIP files as A100](../../../models/dpo_sd15_text2image_v1/config.json). Both run in FP16 at 512 × 512 with 50 PNDM steps and guidance 7.5.

## Inference

Run from the repository root. The first run downloads the weights from Hugging Face. A seeded CPU generator supplies the initial noise for inference on MLU590.

```bash
bash tianyi/platforms/MLU_590/dpo_sd15_text2image_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dpo_sd15_text2image_v1/bench.png
```

## Evaluation

GenEval generates one image for each of the first 100 prompts, using seeds 42 through 141. The detector runs on the CPU in the same Docker image. Both MLU590 and A100 scored **0.6625**, with 78 of 80 single-object prompts and 7 of 20 two-object prompts correct.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model dpo_sd15_text2image_v1
```
