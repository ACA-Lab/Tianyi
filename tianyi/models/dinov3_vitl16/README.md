# DINOv3 ViT-L/16

Extract a 1,024-dimensional, L2-normalized CLS embedding from an RGB image. The A100 implementation uses FP32 and the checkpoint’s Hugging Face image processor. [Checkpoint and processor](https://huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m/tree/3c276edd87d6f6e569ff0c4400e086807d0f3881)

Example input · [scene.jpg](scene.jpg)

```sh
bash tianyi/models/dinov3_vitl16/run.sh --image /workspace/tianyi/models/dinov3_vitl16/scene.jpg --output /outputs/scene.npy
```

DINOv3 classified **80 of 100** EuroSAT query images correctly by 10-nearest-neighbor voting. The run used 100 separate support images and five independent A100 workers. [Split and scoring](../../../evaluation/eurosat_knn/README.md)

```sh
python3 evaluation/eurosat_knn/evaluate.py --model dinov3_vitl16
```
