# Qwen-Image-Layered FP8 on MLU590

[Qwen-Image-Layered](https://huggingface.co/Qwen/Qwen-Image-Layered/tree/8f0ca708dfff6ba1dd5f2d85d78f8c108a040bcf) separates a photograph into four RGBA layers. Its captioner supplies the English prompt. The first run downloads the base components and [T5B's FP8 transformer](https://huggingface.co/T5B/Qwen-Image-Layered-FP8/tree/7886bc65ff44874868e7c2f3f9bfc9adf5b8d70a).

## Inference

Run from the repository root. The MLU computes in BF16 and loads one transformer block at a time from host memory. Sampling uses 50 steps, normalized true CFG 4 and the 640 resolution bucket.

```bash
bash tianyi/platforms/MLU_590/qwen_image_layered_fp8/run.sh \
    --image /outputs/input.png --seed 42 --output-dir /outputs/layers
```

The output directory contains `layer_00.png` through `layer_03.png` in compositing order.

## Evaluation

```bash
python3 evaluation/iss075_layer_reconstruction/evaluate_MLU590.py --model qwen_image_layered_fp8
```

The [ISS075 benchmark](../../../../evaluation/iss075_layer_reconstruction) downloads ten NASA photographs and uses seeds 42–51. As in the A100 run, the first image runs separately from the remaining nine. After compositing the layers over black, mean normalized RGB absolute error was **0.046440** on MLU590 and **0.046288** on A100. Lower is better.
