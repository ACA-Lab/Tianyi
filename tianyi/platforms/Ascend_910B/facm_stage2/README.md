# FACM stage 2 on Ascend 910B

Generate a 256 × 256 image with the [100-epoch EMA checkpoint and VA-VAE](https://huggingface.co/Peterande/FACM).

```bash
bash tianyi/platforms/Ascend_910B/facm_stage2/run.sh --class-labels 207 --seed 42 --output-dir /outputs/facm_stage2
```

Measure [FID and KID](../../../../evaluation/imagenet_class_fid/) on 100 ImageNet classes.

```bash
python3 -m evaluation.imagenet_class_fid.evaluate_ascend910b --model facm_stage2
```
