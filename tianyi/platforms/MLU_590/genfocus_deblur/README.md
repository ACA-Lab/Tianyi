# Genfocus deblurNet

Genfocus restores an all-in-focus photograph from a blurred RGB image.
The K=0 route uses the author's sampler with FLUX.1-dev and the deblurNet
adapter in BF16. It uses 28 steps, guidance 3.5 and the input dimensions.
The launcher downloads the pinned base and adapter on first use.
[Genfocus](https://github.com/rayray9999/Genfocus/tree/54752a13a1357d485fc524b77360183886045f76) ·
[deblurNet](https://huggingface.co/nycu-cplab/Genfocus-Model/tree/65b5b024b1a429ee1beef5da31113a1ce53266db) ·
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev/files?Revision=7a2a78fe44f3a51c8ab95f1b6de4de8148def560)

Example input · [bench-blurred.png](../../../models/genfocus_deblur/bench-blurred.png)

```sh
bash tianyi/platforms/MLU_590/genfocus_deblur/run.sh \
  --image /workspace/tianyi/models/genfocus_deblur/bench-blurred.png \
  --prompt 'Restore sharp edges and fine details on the bench.' \
  --seed 42 --output /outputs/restored.png
```

The evaluation derives 50 blurred inputs from Commons photographs. The
ImgEdit Judge receives each blurred input, clean reference and restoration
in the same order as on A100. [Dataset and scoring](../../../../evaluation/commons_deblur/README.md)

```sh
python3 evaluation/commons_deblur/evaluate_MLU590.py --model genfocus_deblur
```
