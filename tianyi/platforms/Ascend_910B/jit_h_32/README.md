# JiT-H/32 on Ascend 910B

The runner downloads [JiT-H/32](https://huggingface.co/BiliSakura/JiT-diffusers) and generates 512 × 512 images.

```bash
bash tianyi/platforms/Ascend_910B/jit_h_32/run.sh --class-label 'golden retriever' --seed 42 --output-dir /outputs/jit_h_32
```

[Clean-FID](../../../../evaluation/clean_fid/) compares 100 resized images with 50 golden retriever photos from [ImageNet validation](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256). ImageNet access terms apply.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model jit_h_32
```
