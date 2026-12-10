# DINOv3 ViT-S/16+

Extract a 384-dimensional final-layer CLS embedding in FP32 on one A100. The original run used checkpoint revision `80e8850d`. The public revision pinned here has byte-identical weights, model config and processor config. Accept Meta’s download terms and set `HF_TOKEN` before running. [Checkpoint](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m/tree/c93d816fc9e567563bc068f01475bec89cc634a6)

Example input · [digit.png](digit.png)

```sh
bash tianyi/models/dinov3_vits16plus/run.sh --image /workspace/tianyi/models/dinov3_vits16plus/digit.png --output /outputs/digit.npy
python3 evaluation/mnist_feature_knn/evaluate.py --model dinov3_vits16plus
```

The frozen features classified **835/1,000** MNIST queries correctly using cosine 1-nearest-neighbor retrieval. [Dataset and scoring](../../../evaluation/mnist_feature_knn/README.md)
