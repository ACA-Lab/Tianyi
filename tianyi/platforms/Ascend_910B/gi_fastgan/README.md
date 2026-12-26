# GI FastGAN on Ascend 910B

[GI FastGAN](https://huggingface.co/deepsynthbody/deepfake_gi_fastGAN) writes 256 × 256 RGB images to `gi_fastgan` and fourth-channel masks to `gi_fastgan_masks`.

```bash
bash tianyi/platforms/Ascend_910B/gi_fastgan/run.sh --seed 42 --output-dir /outputs/gi_fastgan
```

Measure FID and KID on 100 RGB images against 29 [CVC-ClinicDB frames](https://huggingface.co/datasets/berkaytrhn/cvc-clinicdb).

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model gi_fastgan
```
