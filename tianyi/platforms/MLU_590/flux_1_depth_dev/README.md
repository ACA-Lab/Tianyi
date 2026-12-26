# FLUX.1 Depth [dev] on MLU590

FLUX.1 Depth [dev] uses a caption and a depth map to generate an image with similar layout. The COCO evaluation uses the shared BF16 checkpoint at 512 × 512 with 30 steps and guidance 10. Accept the model terms on Hugging Face and set `HF_TOKEN` before the first download. [Model card](https://huggingface.co/black-forest-labs/FLUX.1-Depth-dev/tree/fb5e9b1bae41b8c8adcea4ea2a87b74dd298f07a)

Example input · [room-depth-control.png](../../../models/flux_1_depth_dev/room-depth-control.png)

```sh
bash tianyi/platforms/MLU_590/flux_1_depth_dev/run.sh \
  --image /workspace/tianyi/models/flux_1_depth_dev/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/flux_depth/bench.png
```

Depth Anything V1 Large produces the conditioning map and estimates the generated depth. The evaluator reports mean Spearman correlation over ten COCO validation cases. [Evaluation protocol](../../../../evaluation/flux_depth_coco/README.md)

```sh
python3 evaluation/flux_depth_coco/evaluate_MLU590.py --model flux_1_depth_dev
```
