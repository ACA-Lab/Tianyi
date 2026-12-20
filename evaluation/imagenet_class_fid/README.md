# ImageNet class-conditioned FID

```sh
python3 evaluation/imagenet_class_fid/evaluate.py --model mar_base
```

On MetaX C500, build the [shared image](../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your assigned render node. Each model writes
`generated/`, `reference/` and `metrics.json` under
`outputs/<model>/imagenet_class_fid_muxic500/`. Use `--output-dir` to keep
multiple runs of the same model.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model dip_imagenet
```

Generate one 256 × 256 image for each ImageNet label 0, 10, …, 990, with seeds 42–141 in that order. Each class has one reference, the lexicographically first validation JPEG for that label across the two pinned shards. The evaluator extracts the archived JPEG bytes and writes both sets to the output directory. The source dataset is subject to the ImageNet access terms. [Reference filenames and hashes](reference.csv) · [ImageNet validation repack](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256/tree/1bd0400450249a7fe90c0aece37d0d03e7ea956a/data)

Clean-FID 0.1.35 extracts 2,048-dimensional Inception features on CPU in batches of 32 by default. FID compares the two 100-image feature distributions. KID uses NumPy seed 42 and 100 subsets, each containing all 100 images per set. Both sets share the same class schedule. These small-sample measurements are specific to this protocol. [Clean-FID implementation](../clean_fid/metrics.py)

FACM stage 2 uses two consistency sampling steps with guidance 1 and the released VA-VAE on MetaX C500.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model facm_stage2
```

MAR-Base uses 64 masked autoregressive iterations, 100 inner diffusion steps and constant guidance 4 on MetaX C500, matching the A100 settings.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model mar_base
```

PixelDiT-XL uses 100 Flow-DPM steps and guidance 2.75 with the epoch-320 checkpoint on MetaX C500.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model pixeldit_xl_imagenet256
```

SiT-ReDi XL/2 uses 30 Euler SDE steps, sigma diffusion and guidance 2.4 on MetaX C500, matching the A100 settings.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model sit_redi_xl2
```

SiT-XL/2 Internal Guidance uses 250 Euler–Maruyama steps with CFG 1.35 and internal guidance 1.4. The scorer uses batches of 16 on both platforms.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model sit_xl_internal_guidance
```

TerDiT uses the 600M ternary EMA weights, 50 diffusion steps and guidance 4 on MetaX C500.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model terdit_600m
```

### Spectral Forcing JiT-700M

Both platforms generate one image per class for labels 0, 10, …, 990 with seeds 42–141. Clean-FID processes 16 images per CPU batch and computes KID with seed 42.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model spectral_forcing_700m
```

### RiT-XL/16

[RiT on C500](../../tianyi/platforms/MUXI_C500/rit_xl/README.md) uses the
same 100 labels, seeds and validation images as A100. With 32 images per
CPU batch, Clean-FID measured **165.031811** on C500 and **163.877203**
on A100. The corresponding KID values were 0.00339438 and 0.00502564.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model rit_xl
```
