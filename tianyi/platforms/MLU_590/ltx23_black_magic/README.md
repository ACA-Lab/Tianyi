# LTX-2.3 Black Magic on MLU590

[Black Magic](https://huggingface.co/FuzzPuppy/LTX-2.3-Black-Magic-LoRA/tree/b1568ba0b26f098eacc6cd9e8b0baef8257c18bb) restores shadow detail in underexposed video. The [A100 workflow](../../../models/ltx23_black_magic/workflow.json) applies the distilled LoRA at 0.5 and Black Magic at 1. The text encoder and VAE run on CPU. The transformer runs eight Euler ancestral CFG++ steps on MLU590 with guidance 1.

## Inference

Place a 17-frame, 576 × 320 clip at 24 fps in `outputs/underexposed.mp4`. The launcher downloads the [pinned weights](../../../models/ltx23_black_magic/config.json) from Hugging Face and mounts `outputs/` at `/outputs`.

```sh
bash tianyi/platforms/MLU_590/ltx23_black_magic/run.sh --video /outputs/underexposed.mp4 --seed 43 --output /outputs/restored.mp4
```

## Evaluation

The [DAVIS evaluation](../../../../evaluation/davis_underexposure/README.md) darkens five validation clips and compares the restored videos with the clean originals. MLU590 averaged **13.520809 dB PSNR** and **0.606939 SSIM**. A100 averaged **13.558449 dB** and **0.607132**.

```sh
python3 evaluation/davis_underexposure/evaluate_MLU590.py --model ltx23_black_magic
```
