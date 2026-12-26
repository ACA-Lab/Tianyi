# Lucy-Edit-Dev on MLU590

[Lucy-Edit-Dev](https://huggingface.co/decart-ai/Lucy-Edit-Dev) edits a video from a text instruction. The first run downloads the model from Hugging Face. The transformer and text encoder use BF16, and the VAE uses FP32. Components move from host memory to one MLU590 as needed.

## Inference

Place the input video in `outputs/`. Both dimensions must be divisible by 16. The pipeline keeps the largest frame count of the form 4n + 1. It pads the right edge to a multiple of 32 and crops the result back to the original width.

```bash
bash tianyi/platforms/MLU_590/lucy_edit_dev/run.sh \
    --video /outputs/input.mp4 --prompt "Make the sky golden at sunset" \
    --seed 42 --output /outputs/sunset.mp4
```

The [sampling settings](../../../models/lucy_edit_dev/config.json) specify 50 steps, guidance 5 and 16 fps. Use `--fps` to change the output frame rate.

## Evaluation

```bash
python3 evaluation/fivebench/evaluate_MLU590.py --model lucy_edit_dev
```

[FiVE-Bench](../../../../evaluation/fivebench/README.md) downloads 100 source clips, annotations and masks from the [dataset](https://huggingface.co/datasets/LIMinghan/FiVE-Fine-Grained-Video-Editing-Benchmark). It scores every eighth frame. SSIM runs in FP32 on CPU, while PSNR, MSE and both CLIP scores run on MLU590. The per-video scores and means are in `outputs/MLU_590/lucy_edit_dev/fivebench/`. Add `--score-only` to reuse the edited videos.
