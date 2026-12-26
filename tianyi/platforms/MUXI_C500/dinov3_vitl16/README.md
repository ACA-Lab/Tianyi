# DINOv3 ViT-L/16 on MetaX C500

DINOv3 ViT-L/16 extracts a 1,024-dimensional image embedding. The launcher uses the same FP32 checkpoint and image processor settings as A100 and saves the L2-normalized CLS embedding as a NumPy array. [Hugging Face checkpoint](https://huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m/tree/3c276edd87d6f6e569ff0c4400e086807d0f3881)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [scene.jpg](../../../models/dinov3_vitl16/scene.jpg)

```sh
bash tianyi/platforms/MUXI_C500/dinov3_vitl16/run.sh \
  --image /workspace/tianyi/models/dinov3_vitl16/scene.jpg --output /outputs/scene.npy
```

The EuroSAT evaluation classifies 100 satellite images using the ten nearest neighbors among 100 separate support images. Both launchers encode five query groups in batches of 16 and then 4. The aligned C500 retest matched all 100 A100 predictions, with 80 classified correctly. [Dataset and scoring](../../../../evaluation/eurosat_knn/README.md)

```sh
python3 -m evaluation.eurosat_knn.evaluate_MUXIC500 --model dinov3_vitl16
```
