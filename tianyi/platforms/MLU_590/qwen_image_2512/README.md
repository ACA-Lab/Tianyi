# Qwen-Image-2512 on MLU590

[Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) generates images from text prompts in Chinese or English. The launcher downloads the checkpoint pinned in the [A100 configuration](../../../models/qwen_image_2512/config.json). It keeps the weights in host memory and moves each layer to the MLU for computation.

## Inference

Run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. The sampler uses these tables to reproduce the A100 initial noise for each seed.

```sh
bash tianyi/platforms/MLU_590/qwen_image_2512/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image_2512/bench.png
```

## GenEval

The evaluation generates one 1664 × 928 image for each of the first 100 GenEval prompts (seeds 42–141). Both platforms use BF16, 50 steps, true CFG 4.0 and the same negative prompt. The detector scores the images on CPU.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_2512
```
