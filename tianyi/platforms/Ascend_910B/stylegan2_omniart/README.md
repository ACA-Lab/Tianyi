# StyleGAN2 OmniArt on Ascend 910B

Generate a 256 × 256 image with the [OmniArt generator](https://huggingface.co/ludusc/stylegan2-omniart).

```bash
bash tianyi/platforms/Ascend_910B/stylegan2_omniart/run.sh --seed 42 --output-dir /outputs/art
```

Compare 100 generated images with 100 [National Gallery of Art paintings](../../../../evaluation/nga_omniart/references.json) using FID and KID.

```bash
python3 -m evaluation.nga_omniart.evaluate_ascend910b
```
