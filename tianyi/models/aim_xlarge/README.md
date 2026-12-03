# AiM XL

Sample a class-conditioned 256 × 256 image with AiM's autoregressive Mamba generator and vector-quantized decoder. Each seed determines a random ImageNet label and the subsequent token draws. The published settings use temperature 1, top-p 0.98, top-k 600 and guidance 5. [Checkpoint](https://huggingface.co/hp-l33/aim-xlarge/tree/8cbec584337862e0f27150bac3255a6bf059eb4e) · [Author implementation](https://github.com/hp-l33/AiM/tree/ea0ca619b030936478d1c9474a4b5b70a590804a)

```sh
bash tianyi/models/aim_xlarge/run.sh --seed 42 --output-dir /outputs/aim_xlarge
python3 evaluation/imagenetv2_kid/evaluate.py --model aim_xlarge --gpus 0 1 2 3
```

Four A100s generated 100 images with 95 distinct sampled labels. Against 10,000 ImageNetV2 matched-frequency images, one A100 measured **0.012155601483585854 KID**. [Dataset and scoring](../../../evaluation/imagenetv2_kid/README.md)
