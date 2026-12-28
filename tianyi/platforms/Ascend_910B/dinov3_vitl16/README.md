# DINOv3 ViT-L/16 on Ascend 910B

Extract a normalized 1,024-dimensional CLS vector with the [Hugging Face checkpoint](https://huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m).

```bash
bash tianyi/platforms/Ascend_910B/dinov3_vitl16/run.sh --image tianyi/models/dinov3_vitl16/scene.jpg --output /outputs/scene.npy
```

Run [EuroSAT 10-NN](../../../../evaluation/eurosat_knn/) on the [RGB dataset](https://huggingface.co/datasets/giswqs/EuroSAT_RGB). One 910B processes five groups of 20 queries in order, encoding the 100 support images for each group.

```bash
bash tianyi/platforms/Ascend_910B/dinov3_vitl16/run.sh --evaluate --output-dir /outputs/eurosat_knn
```
