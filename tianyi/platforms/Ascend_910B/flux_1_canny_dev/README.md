# FLUX.1 Canny [dev] on Ascend 910B

Accept the [model license](https://huggingface.co/black-forest-labs/FLUX.1-Canny-dev) on Hugging Face. The runner downloads the weights and takes a prepared canny map as input.

```bash
bash tianyi/platforms/Ascend_910B/flux_1_canny_dev/run.sh --image /workspace/tianyi/models/flux_1_canny_dev/canny.png --prompt "A wooden bench in a park" --seed 42 --output /outputs/flux_1_canny_dev/sample.png
```

Measure edge F1 on 100 [COCO validation images](../../../../evaluation/flux_canny_coco/).

```bash
python3 evaluation/flux_canny_coco/evaluate_ascend910b.py --model flux_1_canny_dev
```
