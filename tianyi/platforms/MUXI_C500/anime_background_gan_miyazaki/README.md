# AnimeBackgroundGAN-Miyazaki on MetaX C500

AnimeBackgroundGAN-Miyazaki turns a photo into a fixed cartoon style. The launcher downloads the same FP32 checkpoint used on A100. Inference takes one image and limits its long edge to 1,280 pixels. [Model weights](https://huggingface.co/akiyamasho/AnimeBackgroundGAN-Miyazaki/tree/c93786c4e4766e43afd2949ca7314ccad61f1d79)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card. Put `input.jpg` in your input directory.

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/anime_background_gan_miyazaki/run.sh \
  --image /assets/input.jpg --output /outputs/miyazaki.png
```

The example writes `outputs/miyazaki.png`.

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model anime_background_gan_miyazaki
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) uses 50 fixed images. The generator only receives the input image. The Judge receives the original instruction with each image pair. The accepted C500 score was **0.362**.
