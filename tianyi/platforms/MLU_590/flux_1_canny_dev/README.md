# FLUX.1 Canny [dev] on MLU590

FLUX.1 Canny [dev] generates images from captions and edge maps. This adapter uses the same BF16 checkpoint, 1024 × 1024 resolution, 50 steps and guidance 30 as the A100 evaluation. Accept the model terms on Hugging Face and set `HF_TOKEN` before the first download. [Model card](https://huggingface.co/black-forest-labs/FLUX.1-Canny-dev/tree/27c3d8bdc17509b47cf4fd9ba25ab1c7508a69a2)

Example input · [canny.png](../../../models/flux_1_canny_dev/canny.png)

```sh
bash tianyi/platforms/MLU_590/flux_1_canny_dev/run.sh \
  --image /workspace/tianyi/models/flux_1_canny_dev/canny.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/flux_canny/bench.png
```

The evaluator downloads the frozen COCO val2014 subset and measures edge agreement with a three-pixel tolerance. [Evaluation protocol](../../../../evaluation/flux_canny_coco/README.md)

```sh
python3 evaluation/flux_canny_coco/evaluate_MLU590.py --model flux_1_canny_dev
```
