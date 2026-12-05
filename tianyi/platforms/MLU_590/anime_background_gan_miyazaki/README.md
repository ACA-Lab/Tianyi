# CartoonGAN Miyazaki (M000065)

The fixed-style generator runs in FP32. It takes the source image only and scales its longest side down to 1280 pixels when needed.

```bash
bash tianyi/platforms/MLU_590/anime_background_gan_miyazaki/run.sh --image /outputs/photo.jpg --output /outputs/miyazaki.png
python3 evaluation/imgedit/evaluate_MLU590.py --model anime_background_gan_miyazaki
```

The archived MLU590 ImgEdit50 score was **0.368**. The Judge scores the generated image against the dataset instruction and source image.
