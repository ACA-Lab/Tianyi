# Z-Image-Turbo on MLU590

Z-Image-Turbo generates 1024 × 1024 images from text in nine steps with guidance 0. The BF16 model runs on one MLU590. The rotary position calculation uses PyTorch's original complex arithmetic on the CPU. The first run downloads the pinned Hugging Face snapshot shared with A100. [Checkpoint](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) · [Generation settings](../../../models/z_image_turbo/config.json)

```bash
bash tianyi/platforms/MLU_590/z_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo/bench.png
```

The 100-prompt GenEval run scored **0.950** on MLU590 and **0.925** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_turbo
```
