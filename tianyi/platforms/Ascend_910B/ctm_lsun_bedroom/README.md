# CTM LSUN Bedroom on Ascend 910B

Generate a 256 × 256 image in one step with [Sony's EMA checkpoint](https://huggingface.co/Sony/ctm-lsun-bedroom/tree/a2f7bafc6c245a31bed9d45c6b1ce84c61ce3220).

```sh
bash tianyi/platforms/Ascend_910B/ctm_lsun_bedroom/run.sh --seed 42 --output-dir /outputs/ctm_lsun_bedroom
```

Clean-FID compares 100 generated images with the 300 [LSUN bedroom validation images](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes) and reports FID and KID.

```sh
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ctm_lsun_bedroom
```
