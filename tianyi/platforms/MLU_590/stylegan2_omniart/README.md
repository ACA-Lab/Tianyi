# StyleGAN2 OmniArt on MLU590

This StyleGAN2 checkpoint samples artwork in the OmniArt domain.

~~~sh
tianyi/platforms/MLU_590/stylegan2_omniart/run.sh \
  --output-dir /outputs/omniart
python3 evaluation/nga_omniart/evaluate_MLU590.py --model stylegan2_omniart
~~~

The evaluation compares generated artworks with the NGA reference set using FID and KID.
