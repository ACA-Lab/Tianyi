# ImageNetV2 matched-frequency KID

```sh
python3 evaluation/imagenetv2_kid/evaluate.py --model aim_base --gpus 0 1 2 3
```

Four independent A100 workers generate 25 images each, covering seeds 42–141. For each seed, AiM first draws one ImageNet class on the GPU and then samples image tokens from the same random stream. Each shard records the class and output for every seed.

The reference is the complete matched-frequency ImageNetV2 split, with ten photographs for each of 1,000 classes. Clean-FID 0.1.35 extracts 2,048-dimensional Inception features in batches of 32 on one GPU and saves both feature matrices. Polynomial KID uses 100 subsets of 100 images per side and NumPy seed 0, drawing generated rows first. The 100 generated samples cover only a subset of the classes. [ImageNetV2](https://github.com/modestyachts/ImageNetV2) · [Frozen archive](https://huggingface.co/datasets/vaishaal/ImageNetV2/tree/d626240be2538720e83103a0e1178d24aca8b12c) · [Clean-FID](https://github.com/GaParmar/clean-fid)
