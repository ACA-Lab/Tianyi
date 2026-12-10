# FLUX.1 Depth [dev]

Generate a 512 × 512 RGB image from a caption and a prepared depth map. The single-A100 run used BF16 with CPU offload, a CPU noise generator, 30 denoising steps and guidance 10. The publisher hosts the weights on Hugging Face and grants download access through the model page. [Weights](https://huggingface.co/black-forest-labs/FLUX.1-Depth-dev/tree/fb5e9b1bae41b8c8adcea4ea2a87b74dd298f07a)

Example input · [room-depth-control.png](room-depth-control.png)

```sh
bash tianyi/models/flux_1_depth_dev/run.sh --image /workspace/tianyi/models/flux_1_depth_dev/room-depth-control.png --prompt "A blue box in a small room" --seed 42 --output /outputs/cyclist.png
python3 evaluation/flux_depth_coco/evaluate.py --model flux_1_depth_dev
```

The 10 COCO validation images scored **0.9442759344920126** mean Spearman correlation between source and output depth estimates. [Evaluation](../../../evaluation/flux_depth_coco)
