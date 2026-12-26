# FLUX.1 Depth [dev] on Ascend 910B

Accept the [model license](https://huggingface.co/black-forest-labs/FLUX.1-Depth-dev) on Hugging Face. The runner downloads the weights and takes a prepared depth map as input.

```bash
bash tianyi/platforms/Ascend_910B/flux_1_depth_dev/run.sh --image /workspace/tianyi/models/flux_1_depth_dev/room-depth-control.png --prompt "A blue box in a small room" --seed 42 --output /outputs/flux_1_depth_dev/sample.png
```

Measure depth rank correlation on ten [COCO validation images](../../../../evaluation/flux_depth_coco/).

```bash
python3 evaluation/flux_depth_coco/evaluate_ascend910b.py --model flux_1_depth_dev
```
