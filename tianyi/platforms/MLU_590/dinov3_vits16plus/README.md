# DINOv3 ViT-S/16+ on MLU590

DINOv3 ViT-S/16+ encodes an image as a 384-dimensional final-layer CLS embedding. Both runners use the same FP32 checkpoint and image processor. Accept Meta's download terms and set `HF_TOKEN` before running. [Checkpoint](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m/tree/c93d816fc9e567563bc068f01475bec89cc634a6)

Example input · [digit.png](../../../models/dinov3_vits16plus/digit.png)

```bash
bash tianyi/platforms/MLU_590/dinov3_vits16plus/run.sh \
  --image /workspace/tianyi/models/dinov3_vits16plus/digit.png \
  --output /outputs/digit.npy
```

```bash
python3 evaluation/mnist_feature_knn/evaluate_MLU590.py --model dinov3_vits16plus
```

The evaluation classifies 1,000 MNIST test digits by cosine nearest neighbor against 1,000 training digits, with 100 images per class in each split. [Dataset and scoring](../../../../evaluation/mnist_feature_knn/README.md)
