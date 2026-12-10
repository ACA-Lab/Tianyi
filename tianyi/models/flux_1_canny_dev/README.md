# FLUX.1 Canny [dev]

Generate a 1024 × 1024 RGB image from a caption and a prepared canny map. The single-A100 run used BF16 with CPU offload, a CPU noise generator, 50 denoising steps and guidance 30. The publisher hosts the weights on Hugging Face and grants download access through the model page. [Weights](https://huggingface.co/black-forest-labs/FLUX.1-Canny-dev/tree/27c3d8bdc17509b47cf4fd9ba25ab1c7508a69a2)

Example input · [canny.png](canny.png)

```sh
bash tianyi/models/flux_1_canny_dev/run.sh --image /workspace/tianyi/models/flux_1_canny_dev/canny.png --prompt "A wooden bench in a park" --seed 42 --output /outputs/cyclist.png
python3 evaluation/flux_canny_coco/evaluate.py --model flux_1_canny_dev
```

The 100 COCO validation images scored **0.856692109008396** mean edge F1 with a three-pixel tolerance. [Evaluation](../../../evaluation/flux_canny_coco)
