# FaceGen v1

The DCGAN samples a 128-dimensional Gaussian vector on CUDA and generates a 128 × 128 RGB portrait. Torchvision scales each generated image to its own value range before saving. [Checkpoint and generator](https://huggingface.co/LH-Tech-AI/FaceGen-v1/tree/0a0cf6cf3ffb0ea0c5d333ba345cf138b194f613)

```sh
bash tianyi/models/facegen_v1/run.sh --seed 42 --output-dir /outputs/facegen
python3 evaluation/clean_fid/evaluate.py --model facegen_v1
```

One A100 generated 100 portraits from seeds 42–141. Clean-FID against the 96 Commons portraits was **254.419698** and polynomial KID was **0.187145**. CPU scoring used a batch size of 16 and KID seed 42. [Reference portraits](../../../evaluation/commons_portraits/README.md) · [Scoring](../../../evaluation/clean_fid/README.md)
