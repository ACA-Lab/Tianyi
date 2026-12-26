# DINOv3 ViT-S/16+ on MetaX C500

DINOv3 ViT-S/16+ encodes an image as a 384-dimensional CLS feature vector. The C500 launcher uses the same FP32 checkpoint and image preprocessing as A100. Accept Meta's download terms and set `HF_TOKEN` before the first run. [Hugging Face checkpoint](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m/tree/c93d816fc9e567563bc068f01475bec89cc634a6)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [digit.png](../../../models/dinov3_vits16plus/digit.png)

```sh
bash tianyi/platforms/MUXI_C500/dinov3_vits16plus/run.sh \
  --image /workspace/tianyi/models/dinov3_vits16plus/digit.png \
  --output /outputs/digit.npy
```

The evaluation uses 1,000 MNIST training images as support and classifies 1,000 test images by cosine nearest neighbor. Both platforms classified 835 test images correctly. [Dataset and scoring](../../../../evaluation/mnist_feature_knn/README.md)

```sh
python3 -m evaluation.mnist_feature_knn.evaluate_MUXIC500 --model dinov3_vits16plus
```
