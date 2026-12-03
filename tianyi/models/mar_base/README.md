# MAR-Base

Generate a 256 × 256 image from an ImageNet class label. The launcher retrieves the MAR-Base sampler, its weights and the KL-16 autoencoder from the same Hub revision. Sampling uses 64 masked autoregressive iterations, 100 inner diffusion steps, constant guidance 4 and temperature 1. [MAR release](https://huggingface.co/jadechoghari/mar/tree/a89a6d383f64d686dd08f5438a706ef48fe44540)

```sh
bash tianyi/models/mar_base/run.sh --class-labels 207 --seed 42 --output-dir /outputs/mar_base
python3 evaluation/imagenet_class_fid/evaluate.py --model mar_base
```

On one A100, MAR-Base generated one image for each of 100 ImageNet classes. Against 100 validation photographs from those classes, Clean-FID gave FID **171.217350** and KID **0.0165438871**. [Evaluation](../../../evaluation/imagenet_class_fid/README.md)
