# AnimeBackgroundGAN Shinkai on Ascend 910B

Save a photo as `outputs/input.jpg`. The runner downloads the [Shinkai weights](https://huggingface.co/akiyamasho/AnimeBackgroundGAN-Shinkai) and limits the longer side to 1280 pixels.

```bash
bash tianyi/platforms/Ascend_910B/anime_background_gan_shinkai/run.sh --image /outputs/input.jpg --output /outputs/shinkai.png
```

Score all 50 [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit) photos. The style is fixed, so only the Judge uses the prompts.

```bash
python3 -m evaluation.imgedit.evaluate_ascend910b --model anime_background_gan_shinkai
```
