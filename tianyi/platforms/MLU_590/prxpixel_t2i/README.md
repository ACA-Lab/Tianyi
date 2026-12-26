# Photoroom PRXPixel on MLU590

PRXPixel generates images by denoising RGB pixels directly. This entry uses Photoroom's pinned [BF16 checkpoint](https://huggingface.co/Photoroom/prxpixel-t2i/tree/bcd5e63f072257a220c5d0ba039c97657398b1c2) and the shared A100 sampling configuration of 1024 × 1024, 28 steps and guidance 5.0. The Qwen3-VL text encoder and denoiser move to the MLU in turn.

## Inference

```sh
bash tianyi/platforms/MLU_590/prxpixel_t2i/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model prxpixel_t2i
```

GenEval generates one image for each of the first 100 prompts with seeds 42–141.
