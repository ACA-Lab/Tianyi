# AnimeBackgroundGAN-Hosoda on MetaX C500

Hosoda applies a fixed cartoon style to a photo. C500 and A100 use the same
FP32 checkpoint and resize images whose long edge exceeds 1,280 pixels.
[Model weights](https://huggingface.co/akiyamasho/AnimeBackgroundGAN-Hosoda/tree/088b541fd09b113b286fbd032b3ed3a77f5953ca)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [castle.jpg](../../../models/anime_background_gan_hosoda/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/anime_background_gan_hosoda/run.sh \
  --image /workspace/tianyi/models/anime_background_gan_hosoda/castle.jpg \
  --output /outputs/hosoda.png
```

## Evaluation

The ImgEdit evaluation uses 50 fixed source images. The generator receives
the image and the Judge receives the original editing instruction.
The paired run scored **0.348** for C500 outputs and **0.346** for A100 outputs
using the same A100 Judge. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

Generate the 50 ImgEdit outputs on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model anime_background_gan_hosoda --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model anime_background_gan_hosoda --phase generate
```

Share or copy `outputs/anime_background_gan_hosoda/imgedit50_muxic500/`
to the same path on the A100 host. Run the reference Judge there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model anime_background_gan_hosoda --phase score --a100-judge
```
