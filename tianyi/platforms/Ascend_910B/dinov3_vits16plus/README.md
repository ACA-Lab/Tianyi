# DINOv3 ViT-S/16+ on Ascend 910B

Accept the [checkpoint terms](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m) and sign in with `hf auth login` on the host. The runner saves a 384-dimensional FP32 CLS vector.

```bash
bash tianyi/platforms/Ascend_910B/dinov3_vits16plus/run.sh --image tianyi/models/dinov3_vits16plus/digit.png --output /outputs/digit.npy
```

[MNIST 1-NN](../../../../evaluation/mnist_feature_knn/) downloads the data through torchvision and uses the first 100 examples per digit in each split.

```bash
bash tianyi/platforms/Ascend_910B/dinov3_vits16plus/run.sh --evaluate --output-dir /outputs/mnist
```
