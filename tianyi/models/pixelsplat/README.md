# pixelSplat

Render three target views of a RealEstate10K scene from two posed context images on one A100. The launcher accepts the author's chunked dataset and view index. It uses the RealEstate10K checkpoint with the convolutional feed-forward layers from its training revision. [Author source](https://github.com/dcharatan/pixelsplat/tree/59d420a409cd0f059366808a9f956001536b55f1) · [Training revision](https://github.com/dcharatan/pixelsplat/blob/2331f53458b8efa3975ec3cf1c2e54a6c69b5c9c/src/model/encoder/epipolar/epipolar_transformer.py) · [Checkpoint](https://huggingface.co/dylanebert/pixelSplat/blob/f66c00e4f43b7347f61eee8801f19c5a09405d10/re10k.ckpt)

```sh
bash tianyi/models/pixelsplat/run.sh --dataset /outputs/re10k_subset --output-dir /outputs/rendered
python3 evaluation/re10k_subset/evaluate.py --model pixelsplat
```

The recorded RealEstate10K subset run covered 38 scenes and 114 target views, with mean PSNR **12.694924011157124 dB** and SSIM **0.3867084913347897**. [Evaluation](../../../evaluation/re10k_subset/README.md)
