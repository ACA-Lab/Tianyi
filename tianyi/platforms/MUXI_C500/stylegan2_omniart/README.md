# StyleGAN2 OmniArt on MetaX C500

StyleGAN2 OmniArt generates 256 × 256 paintings from Gaussian latents. The
C500 runner uses the original StyleGAN2 PyTorch operators and downloads the
[OmniArt checkpoint](https://huggingface.co/ludusc/stylegan2-omniart/tree/12825670f95c243abea4b5927d89389383631303)
from Hugging Face.

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. Run these commands from the repository root.

```bash
bash tianyi/platforms/MUXI_C500/stylegan2_omniart/run.sh \
  --seed 42 --count 4 --output-dir /outputs/stylegan2_omniart
python -m evaluation.nga_omniart.evaluate_MUXIC500
```

The [NGA evaluation](../../../../evaluation/nga_omniart/README.md) compares
100 generated images with 100 open-access paintings using FID and KID.
