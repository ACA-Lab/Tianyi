# NVIDIA Qwen-Image-Flash on MLU590

[Qwen-Image-Flash](https://huggingface.co/nvidia/Qwen-Image-Flash) is NVIDIA's distilled Qwen-Image model for four-step text-to-image generation. The entry downloads the pinned BF16 checkpoint and shares the A100 settings of 1024 × 1024 output and true CFG 1.0. Sequential offload moves weights to the MLU layer by layer and keeps inactive weights in host memory.

## Inference

```sh
bash tianyi/platforms/MLU_590/qwen_image_flash/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_flash
```

GenEval generates one image for each of the first 100 prompts with seeds 42–141.
