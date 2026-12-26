# AnimeBackgroundGAN-Shinkai on MetaX C500

AnimeBackgroundGAN-Shinkai turns a photo into a fixed cartoon style. The launcher downloads the same FP32 checkpoint used on A100. Inference takes one image and limits its long edge to 1,280 pixels. [Model weights](https://huggingface.co/akiyamasho/AnimeBackgroundGAN-Shinkai/tree/d162ca947aab5aa943c3586bda550812831d5cf4)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/anime_background_gan_shinkai/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/anime_background_gan_shinkai/run.sh \
  --image /workspace/tianyi/models/anime_background_gan_shinkai/castle.jpg \
  --output /outputs/shinkai.png
```

The example writes `outputs/shinkai.png`.

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model anime_background_gan_shinkai --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model anime_background_gan_shinkai --phase generate
```

Share or copy `outputs/anime_background_gan_shinkai/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model anime_background_gan_shinkai --phase score --a100-judge
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) uses 50 fixed images. The generator only receives the input image. The Judge receives the original instruction with each image pair. The accepted C500 score was **0.402**.
