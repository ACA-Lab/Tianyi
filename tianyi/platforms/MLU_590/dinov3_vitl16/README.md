# DINOv3 ViT-L/16 on MLU590

DINOv3 ViT-L/16 extracts a 1,024-dimensional, L2-normalized CLS embedding from an RGB image. The runner uses FP32 and downloads the [checkpoint and image processor](https://huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m/tree/3c276edd87d6f6e569ff0c4400e086807d0f3881).

Example input · [scene.jpg](../../../models/dinov3_vitl16/scene.jpg)

```sh
bash tianyi/platforms/MLU_590/dinov3_vitl16/run.sh \
  --image /workspace/tianyi/models/dinov3_vitl16/scene.jpg --output /outputs/scene.npy
```

The EuroSAT evaluation uses 100 support images and 100 query images, with the same 10-nearest-neighbor classifier as A100.

```sh
python3 evaluation/eurosat_knn/evaluate_MLU590.py --model dinov3_vitl16
```
