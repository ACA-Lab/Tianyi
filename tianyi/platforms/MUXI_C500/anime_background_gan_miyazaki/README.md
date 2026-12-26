# AnimeBackgroundGAN-Miyazaki on MetaX C500

AnimeBackgroundGAN-Miyazaki turns a photo into a fixed cartoon style. The launcher downloads the same FP32 checkpoint used on A100. Inference takes one image and limits its long edge to 1,280 pixels. [Model weights](https://huggingface.co/akiyamasho/AnimeBackgroundGAN-Miyazaki/tree/c93786c4e4766e43afd2949ca7314ccad61f1d79)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/anime_background_gan_miyazaki/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/anime_background_gan_miyazaki/run.sh \
  --image /workspace/tianyi/models/anime_background_gan_miyazaki/castle.jpg \
  --output /outputs/miyazaki.png
```

The example writes `outputs/miyazaki.png`.

## Evaluation

Prepare the ImgEdit inputs and generate 50 images on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model anime_background_gan_miyazaki --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model anime_background_gan_miyazaki --phase generate
```

Share or copy `outputs/anime_background_gan_miyazaki/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model anime_background_gan_miyazaki --phase score --a100-judge
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) uses 50 fixed images. The generator only receives the input image. The Judge receives the original instruction with each image pair. The accepted C500 score was **0.362**.
