# AnimeBackgroundGAN-Miyazaki

The generator applies a fixed cartoon style to the source image. For this benchmark the Judge receives the original editing instruction, while the image-only network receives only RGB pixels converted to BGR. Images larger than 1,280 pixels on the long side are downscaled with Lanczos before FP32 inference. Each model uses its own style checkpoint and shares the CartoonGAN network. [Model weights](https://huggingface.co/akiyamasho/AnimeBackgroundGAN-Miyazaki/tree/c93786c4e4766e43afd2949ca7314ccad61f1d79) · [Author's demo](https://huggingface.co/spaces/akiyamasho/AnimeBackgroundGAN/tree/d687de39c2da439dfe90f1184cc4ef56121389e7) · [Network and MIT license](https://github.com/Yijunmaverick/CartoonGAN-Test-Pytorch-Torch/tree/e0414a321515d1bff16c136fa8d8ba9836f2e8cb)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/anime_background_gan_miyazaki/run.sh \
  --image /workspace/tianyi/models/anime_background_gan_miyazaki/castle.jpg \
  --prompt 'Turn the castle into a cartoon.' \
  --seed 42 --output /outputs/edited.png
```

The shared launcher requires a prompt. This model uses only the image inputs.

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model anime_background_gan_miyazaki
```

The archived A100 run `M000065-edit-12` scored all 50 images. The ImgEdit Judge mean was **1.77/5 (0.354)**. The Judge recorded 2 ordering violations and retained the original ratings. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
