# Genfocus deblurNet on MetaX C500

Genfocus restores an all-in-focus photograph from a blurred image. The shared A100 runner uses the author's K=0 route, the deblurNet adapter on BF16 FLUX.1-dev, 28 steps, guidance 3.5 and the input dimensions. [Author code](https://github.com/rayray9999/Genfocus/tree/54752a13a1357d485fc524b77360183886045f76) · [Adapter weights](https://huggingface.co/nycu-cplab/Genfocus-Model/tree/65b5b024b1a429ee1beef5da31113a1ce53266db) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE`, and put the input photograph in the mounted output directory.

```sh
tianyi/platforms/MUXI_C500/genfocus_deblur/run.sh \
  --image /outputs/blurred.png --prompt 'a sharp photo with everything in focus' \
  --seed 42 --output /outputs/restored.png
```

The [Commons evaluation](../../../../evaluation/commons_deblur/README.md) uses the same 50 image pairs and seeds as A100. ImgEdit Judge receives the blurred input, clean reference and restored output in that order.

```sh
python3 -m evaluation.commons_deblur.evaluate_MUXIC500 --model genfocus_deblur
```
