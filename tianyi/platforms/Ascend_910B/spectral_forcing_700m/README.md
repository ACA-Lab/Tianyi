# Spectral Forcing JiT-700M on Ascend 910B

The runner downloads the [60-epoch checkpoint](https://huggingface.co/weepiess2383/Spectral_Forcing) and uses its first EMA to generate 256 × 256 images.

```bash
bash tianyi/platforms/Ascend_910B/spectral_forcing_700m/run.sh --class-labels 207 --seed 42 --output-dir /outputs/spectral_forcing
```

[Evaluation](../../../../evaluation/imagenet_class_fid/) compares one image per class with 100 [ImageNet validation photos](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256). ImageNet access terms apply.

```bash
python3 -m evaluation.imagenet_class_fid.evaluate_ascend910b --model spectral_forcing_700m
```
