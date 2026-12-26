# Qwen Image Edit 2511 Unblur Upscale

This LoRA restores detail in a low-resolution image using the BF16 Qwen
Image Edit 2511 pipeline. The benchmark converts the source to RGB,
resizes it to 512 × 512, applies Gaussian blur with radius 2.5 at
256 × 256, and resizes it back to 512 × 512. Sampling uses 16 steps,
true CFG 4, a CPU seed, and 768 × 768 output.

The launcher uses the shared MLU image and downloads pinned weights from
Hugging Face. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)
· [Unblur Upscale LoRA](https://huggingface.co/prithivMLmods/Qwen-Image-Edit-2511-Unblur-Upscale/tree/365faf9244e381bf5ac1a6d124eb2a1d1ed857ff)

Example input · [bench-blurred.png](../../../models/qwen_edit_2511_unblur_upscale/bench-blurred.png)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_2511_unblur_upscale/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_unblur_upscale/bench-blurred.png \
  --prompt 'Restore sharp edges and fine details on the bench.' \
  --seed 42 --output /outputs/restored.png
```

ImgEdit Judge compares the 50 results with the original unblurred fixtures.
[ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_unblur_upscale
```
